import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline, prompts
from telugu_book.config import Config
from telugu_book.generation import ensure_bhavam, review_verse_fields
from telugu_book.models import Chapter, Verse, WordMeaning
from telugu_book.quality import bhavam_min_words, needs_rerun, quality_flags
from telugu_book.web import INDEX_HTML, JobManager, parse_progress

DETAILED = " ".join(f"భావవివరణపదం{i}" for i in range(90)) + "."


def make_verse(**kw):
    base = dict(
        id="v000001", global_index=1, chapter_index=1, number="1",
        devanagari="धर्मः कर्म", telugu="ధర్మః కర్మ",
        pratipadartha=[WordMeaning("ధర్మం", "కర్తవ్యం")],
        tatparyam="కర్తవ్యాన్ని శ్రద్ధగా చేయాలి.",
        summary="కర్తవ్యాన్ని శ్రద్ధగా చేయడం వల్ల బాధ్యత నెరవేరుతుంది.",
        bhavam="చిన్న భావం.", status="done")
    base.update(kw)
    return Verse(**base)


class BhavamLLM:
    def __init__(self, replies=None):
        self.replies = list(replies or [DETAILED])
        self.calls = 0
        self.prompts = []
        self.max_tokens = []

    def generate(self, system, prompt, json_mode=False, temperature=0.2,
                 max_tokens=None, context_tokens=None):
        self.calls += 1
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        reply = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return json.dumps({"bhavam": reply, "note": ""}, ensure_ascii=False)


class DetailedBhavamTests(unittest.TestCase):
    def test_prompts_are_detailed_everywhere(self):
        verse = make_verse()
        texts = [
            prompts.single_verse(verse.devanagari, "ctx")[1],
            prompts.bhavam_and_note(
                verse.devanagari, verse.tatparyam, verse.summary, "ctx")[1],
            prompts.review_fields(
                verse.devanagari, "ctx", "{}", verse.tatparyam,
                verse.summary, verse.bhavam)[1],
        ]
        for text in texts:
            self.assertIn("80-150 words", text)
            self.assertIn("4-7 sentences", text)
            self.assertIn("at least as long as the vivaranam", text)
            self.assertIn("speaker's intent", text)
            self.assertNotIn("shorter than tatparyam", text)
            self.assertNotIn("1-2 sentences", text)

    def test_validator_accepts_long_rejects_short_with_minimum(self):
        verse = make_verse()
        llm = BhavamLLM(["చిన్న భావం.", DETAILED])
        ensure_bhavam(llm, verse, force=True, context="ctx")
        self.assertEqual(llm.calls, 2)
        self.assertEqual(verse.bhavam, DETAILED)
        self.assertIn("at least 40 words", llm.prompts[1])
        self.assertGreaterEqual(llm.max_tokens[0], 1000)

    def test_best_effort_after_retries_and_quality_flag(self):
        verse = make_verse()
        llm = BhavamLLM(["కొంచెం పెద్ద భావ వివరణ ఇది."])
        ensure_bhavam(llm, verse, force=True)
        self.assertEqual(llm.calls, 3)
        self.assertEqual(verse.bhavam, "కొంచెం పెద్ద భావ వివరణ ఇది.")
        self.assertIn("bhavam too short", quality_flags(verse))
        self.assertFalse(needs_rerun(["bhavam too short"]))
        self.assertGreaterEqual(
            bhavam_min_words(verse.tatparyam, verse.summary), 40)

    def test_review_must_not_shrink_bhavam(self):
        class ReviewLLM:
            def generate(self, *args, **kwargs):
                return json.dumps({
                    "pratipadartha": "ధర్మం = కర్తవ్యం",
                    "tatparyam": "కర్తవ్యాన్ని శ్రద్ధగా చేయాలి.",
                    "vivaranam": "కర్తవ్యాన్ని శ్రద్ధగా చేయడం వల్ల "
                                 "బాధ్యత నెరవేరుతుంది.",
                    "bhavam": "చిన్న భావం.",
                }, ensure_ascii=False)

        verse = make_verse(bhavam=DETAILED)
        review_verse_fields(ReviewLLM(), verse)
        self.assertEqual(verse.bhavam, DETAILED)


class RegenerateBhavamPipelineTests(unittest.TestCase):
    def make_book(self, root: Path):
        output = root / "output"
        checkpoint = output / ".checkpoint-telugu-book"
        (checkpoint / "verses").mkdir(parents=True)
        (checkpoint / "images").mkdir(parents=True)
        chapter = Chapter(1, "प्रथमोऽध्यायः", "ప్రథమోఽధ్యాయః", 1)
        verses = [make_verse(),
                  make_verse(id="v000002", global_index=2, number="2")]
        verses[0].image_path = str(checkpoint / "images" / "v000001.png")
        (checkpoint / "segmentation.json").write_text(json.dumps({
            "chapters": [chapter.to_dict()],
            "verses": [v.to_dict() for v in verses],
        }, ensure_ascii=False), encoding="utf-8")
        for verse in verses:
            (checkpoint / "verses" / f"{verse.id}.json").write_text(
                json.dumps(verse.to_dict(), ensure_ascii=False),
                encoding="utf-8")
        (checkpoint / "introduction.json").write_text(json.dumps(
            {"fingerprint": "old", "text": "పుస్తక పరిచయం."},
            ensure_ascii=False), encoding="utf-8")
        (checkpoint / "images" / "cover.png").write_bytes(b"old-cover")
        (checkpoint / "images" / "v000001.png").write_bytes(b"old-scene")
        (output / "telugu-book.docx").write_bytes(b"old-docx")
        (output / "telugu-book.pdf").write_bytes(b"old-pdf")
        (output / "review-overrides.json").write_text(json.dumps({
            "v000001": {"bhavam": "పాత సమీక్ష భావం.", "reviewed": True},
        }, ensure_ascii=False), encoding="utf-8")
        return output, checkpoint, verses

    def run_bhavam(self, root, llm, target=None, cancel_event=None):
        config = Config(
            output_dir=root / "output", title="పుస్తకం", bhavam_only=True,
            regenerate_bhavam_target=target, workers=1,
            cancel_event=cancel_event)
        originals = {name: getattr(pipeline, name) for name in (
            "build_docx", "convert_docx_to_pdf", "pdf_outline_pages")}

        def build_docx(chapters, verses, path, *args, **kwargs):
            Path(path).write_bytes(
                b"new-docx:" + "|".join(v.bhavam for v in verses).encode())

        pipeline.build_docx = build_docx
        pipeline.convert_docx_to_pdf = (
            lambda docx, pdf, **kw: Path(pdf).write_bytes(
                b"new-pdf:" + Path(docx).read_bytes()))
        pipeline.pdf_outline_pages = lambda _path: {}
        try:
            return pipeline.run_pipeline(config, llm=llm)
        finally:
            for name, value in originals.items():
                setattr(pipeline, name, value)

    def test_regenerate_all_reuses_other_fields_and_rebuilds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, checkpoint, verses = self.make_book(root)
            report = self.run_bhavam(root, BhavamLLM())
            self.assertEqual(report["bhavam_regenerated"], 2)
            self.assertEqual(report["bhavam_skipped"], 0)
            for verse in verses:
                saved = json.loads(
                    (checkpoint / "verses" / f"{verse.id}.json")
                    .read_text(encoding="utf-8"))
                self.assertEqual(saved["bhavam"], DETAILED)
                self.assertEqual(saved["tatparyam"], verse.tatparyam)
                self.assertEqual(saved["summary"], verse.summary)
                self.assertEqual(saved["pratipadartha"],
                                 [{"word": w.word, "meaning": w.meaning} for w in verse.pratipadartha])
            self.assertEqual((checkpoint / "images" / "cover.png")
                             .read_bytes(), b"old-cover")
            self.assertTrue((output / "telugu-book.docx").read_bytes()
                            .startswith(b"new-docx:"))
            self.assertTrue((output / "telugu-book.pdf").read_bytes()
                            .startswith(b"new-pdf:"))
            overrides = json.loads((output / "review-overrides.json")
                                   .read_text(encoding="utf-8"))
            self.assertNotIn("bhavam", overrides["v000001"])

    def test_single_verse_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _output, checkpoint, _verses = self.make_book(root)
            report = self.run_bhavam(root, BhavamLLM(), target="v000002")
            self.assertEqual(report["bhavam_regenerated"], 1)
            first = json.loads((checkpoint / "verses" / "v000001.json")
                               .read_text(encoding="utf-8"))
            self.assertEqual(first["bhavam"], "పాత సమీక్ష భావం.")

    def test_failure_keeps_old_bhavam_and_book(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, checkpoint, _verses = self.make_book(root)
            with self.assertRaises(RuntimeError) as caught:
                self.run_bhavam(root, BhavamLLM([ValueError("boom")]))
            self.assertIn("previous bhavam and book are kept",
                          str(caught.exception))
            saved = json.loads((checkpoint / "verses" / "v000001.json")
                               .read_text(encoding="utf-8"))
            self.assertEqual(saved["bhavam"], "పాత సమీక్ష భావం.")
            self.assertEqual((output / "telugu-book.docx").read_bytes(),
                             b"old-docx")
            self.assertEqual((output / "telugu-book.pdf").read_bytes(),
                             b"old-pdf")

    def test_stop_then_resume_remaining(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _output, checkpoint, _verses = self.make_book(root)
            cancel = threading.Event()
            llm = BhavamLLM()
            original = llm.generate

            def generate(*args, **kwargs):
                result = original(*args, **kwargs)
                cancel.set()
                return result

            llm.generate = generate
            with self.assertRaises(pipeline.PipelineCancelled):
                self.run_bhavam(root, llm, cancel_event=cancel)
            report = self.run_bhavam(root, BhavamLLM())
            self.assertEqual(report["bhavam_regenerated"], 1)
            for vid in ("v000001", "v000002"):
                saved = json.loads(
                    (checkpoint / "verses" / f"{vid}.json")
                    .read_text(encoding="utf-8"))
                self.assertEqual(saved["bhavam"], DETAILED)


class RegenerateBhavamWebTests(unittest.TestCase):
    def test_ui_and_progress(self):
        for text in ("Regenerate bhavam", "Regenerate all bhavam",
                     "Regenerate this bhavam", "detailed description",
                     "keep their old bhavam on ordinary Resume"):
            self.assertIn(text, INDEX_HTML)
        self.assertEqual(
            parse_progress("Regenerate bhavam 2/10: verse 2")[0],
            "generation")

    def test_manager_sets_operation_and_only_model_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp))
            job_dir = manager.jobs_dir / ("a" * 12)
            checkpoint = (job_dir / "output" / ".checkpoint-telugu-book")
            checkpoint.mkdir(parents=True)
            (checkpoint / "segmentation.json").write_text("{}")
            job = {
                "id": "a" * 12, "title": "Book", "status": "done",
                "source_type": "local", "source_name": "book.pdf",
                "options": {"model": "old", "workers": "4",
                            "image_model": "keep-me",
                            "output_name": "telugu-book"},
                "report": None, "error": "", "stage": "done",
                "progress": 100, "detail": "",
            }
            manager.jobs[job["id"]] = job
            started = []
            manager.start = lambda j: started.append(j["id"])
            manager.regenerate_bhavam(
                job, options={"model": "gemma4:31b", "workers": "2",
                              "image_model": "must-not-apply"},
                target="v000001")
            self.assertEqual(job["operation"], "regenerate-bhavam")
            self.assertEqual(job["bhavam_regeneration_target"], "v000001")
            self.assertEqual(job["options"]["model"], "gemma4:31b")
            self.assertEqual(job["options"]["workers"], 2)
            self.assertEqual(job["options"]["image_model"], "keep-me")
            self.assertEqual(started, [job["id"]])


if __name__ == "__main__":
    unittest.main()
