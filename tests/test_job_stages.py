"""Selected-job progress stages are per job type, plain labels only.

Sarat's screenshot: a PDF Telugu book showed a ticked
"Local transcription (YouTube)" stage among ten stages and asked why
all were needed.  Each job type now shows only its own steps.
"""
import unittest

from telugu_book.web import (
    INDEX_HTML, job_kind, parse_progress, stage_label, stages_for_job)


def labels(job):
    return [label for _key, label in stages_for_job(job)]


def keys(job):
    return [key for key, _label in stages_for_job(job)]


PDF_JOB = {"source_type": "upload", "options": {"images": True},
           "stage": "correction"}
SCANNED_JOB = {"source_type": "upload",
               "options": {"conversion_mode": "telugu-text",
                           "images": False},
               "stage": "ocr"}
WEBSITE_JOB = {"source_type": "website", "options": {"images": True},
               "stage": "generation"}
YOUTUBE_JOB = {"source_type": "youtube", "options": {"images": True},
               "stage": "transcription"}


class StagesPerTypeTests(unittest.TestCase):
    def test_pdf_book_stages_no_transcription(self):
        self.assertEqual(
            labels(PDF_JOB),
            ["Upload", "OCR", "Correction", "Segmentation (no model call)",
             "Telugu meanings", "Images", "Word/PDF"])
        self.assertNotIn("transcription", keys(PDF_JOB))

    def test_pdf_book_images_hidden_when_off(self):
        job = {"source_type": "url", "options": {"images": False}}
        self.assertNotIn("Images", labels(job))

    def test_scanned_only_three_stages(self):
        self.assertEqual(labels(SCANNED_JOB),
                         ["Upload", "OCR", "Searchable Text PDF (no model call)"])

    def test_website_stages(self):
        self.assertEqual(
            labels(WEBSITE_JOB),
            ["Fetch", "Extract", "Telugu meanings", "Images", "Book"])
        self.assertNotIn("ocr", keys(WEBSITE_JOB))

    def test_youtube_stages(self):
        self.assertEqual(
            labels(YOUTUBE_JOB),
            ["Fetch audio", "Transcribe", "Telugu", "Images", "Book"])

    def test_job_kind(self):
        self.assertEqual(job_kind(PDF_JOB), "pdf")
        self.assertEqual(job_kind(SCANNED_JOB), "scanned")
        self.assertEqual(job_kind(WEBSITE_JOB), "website")
        self.assertEqual(job_kind(YOUTUBE_JOB), "youtube")

    def test_stage_label_plain_and_never_irrelevant(self):
        self.assertEqual(stage_label(PDF_JOB), "Correction")
        self.assertEqual(stage_label(YOUTUBE_JOB), "Transcribe")
        self.assertEqual(stage_label({**PDF_JOB, "stage": "queued"}),
                         "Queued")
        self.assertEqual(stage_label({**PDF_JOB, "stage": "done"}),
                         "Done")
        # Stale stage from another type maps to a relevant step.
        self.assertEqual(
            stage_label({**PDF_JOB, "stage": "transcription"}),
            "Telugu meanings")
        self.assertEqual(
            stage_label({**SCANNED_JOB, "stage": "generation"}),
            "Searchable Text PDF (no model call)")


class ParseProgressStageTests(unittest.TestCase):
    def test_correction_complete_no_percent_from_page_index(self):
        # Parallel correction: page 713/713 can finish first; the old
        # mapping pinned the bar at 50% as if correction were done.
        self.assertEqual(
            parse_progress("page 713/713: correction complete"),
            ("correction", None))

    def test_verse_correction_is_correction_not_ocr(self):
        self.assertEqual(
            parse_progress("verse 900/4137: verse OCR correction complete"),
            ("correction", None))
        self.assertEqual(
            parse_progress("Verse-level OCR correction: 4137 verse(s)"),
            ("correction", None))

    def test_generation_start_lines(self):
        for line in ("Parallel verse generation: 3893 verse(s)",
                     "Generation mode: single (one LLM call per verse)",
                     "verse 300/4137: tatparyam (40 source chars)",
                     "Quality auto-flag: 3/4137 verse(s) flagged"):
            self.assertEqual(parse_progress(line)[0], "generation", line)

    def test_unrecognized_line_keeps_current_stage(self):
        self.assertEqual(parse_progress("some heartbeat note"),
                         (None, None))

    def test_scanned_stages_only(self):
        self.assertEqual(
            parse_progress("page 5/10 (PDF page 5): rendering/OCR",
                           kind="scanned")[0], "ocr")
        self.assertEqual(
            parse_progress("Searchable PDF written: x.pdf",
                           kind="scanned")[0], "book")
        self.assertEqual(
            parse_progress("Segmentation: 10 page(s), 10 segment(s)",
                           kind="scanned")[0], "book")
        self.assertEqual(
            parse_progress("page 5/10: correction complete",
                           kind="scanned")[0], "ocr")

    def test_website_fetch_extract_not_ocr(self):
        self.assertEqual(
            parse_progress("Fetching website: https://x",
                           kind="website")[0], "download")
        self.assertEqual(
            parse_progress("Website fetched: 'T', 9 readable block(s)",
                           kind="website")[0], "extract")
        self.assertEqual(
            parse_progress("Segmentation: 1 chapter(s), 9 segment(s)",
                           kind="website")[0], "extract")


class UiStageTests(unittest.TestCase):
    def test_ui_uses_per_job_stages_and_plain_label(self):
        self.assertIn("const jobStages=(j.stages&&j.stages.length)"
                      "?j.stages:stages;", INDEX_HTML)
        self.assertIn("j.stage_label||j.stage", INDEX_HTML)
        self.assertNotIn("Local transcription (YouTube)", INDEX_HTML)
        self.assertNotIn("Download / upload / fetch audio", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
