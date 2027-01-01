"""Prose/YouTube translation repair: Telugu passthrough, chunking,
length-ratio gate, repetition/title/language sanity, Resume repair."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline
from telugu_book.config import Config
from telugu_book.generation import translate_paragraph
from telugu_book.models import Verse
from telugu_book import APP_BUILD, BUILD_LOG_LINE
from telugu_book.prose_text import (has_repetition_loop, is_telugu_text,
                                    trim_repetition)
from telugu_book.web import INDEX_HTML
from telugu_book.quality import quality_flags
from telugu_book.youtube import (clean_youtube_title,
                                metadata_language_hint, normalize_segments)

TELUGU = ("కాళికా అష్టకం తెలుగులో అర్థంతో పాడే భక్తి గీతం ఇది. "
          "అమ్మవారి కృప కోసం భక్తులు ఈ స్తోత్రాన్ని పఠిస్తారు. ") * 4


def verse(source, language="english", translation=""):
    return Verse(id="v000001", global_index=1, chapter_index=1,
                 number="1", devanagari=source, source_text=source,
                 translation=translation, source_language=language,
                 kind="paragraph")


class FakeLLM:
    total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.kwargs = []

    def generate(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        if self.replies:
            return self.replies.pop(0)
        return " ".join(f"పదం{i}" for i in range(60)) + "."


class PassthroughTests(unittest.TestCase):
    def test_telugu_transcript_zero_llm_even_if_language_tamil(self):
        llm = FakeLLM([])
        v = verse(TELUGU, language="tamil")
        translate_paragraph(llm, v, quality_review=False)
        self.assertEqual(llm.prompts, [])
        self.assertEqual(v.status, "done")
        self.assertIn("కాళికా అష్టకం", v.translation)

    def test_mixed_telugu_english_translates_only_english(self):
        llm = FakeLLM([" ".join(f"అనువాదం{i}" for i in range(12)) + "."])
        source = TELUGU + ("This English sentence explains the meaning "
                           "of the hymn for devotees listening today.")
        v = verse(source, language="telugu")
        translate_paragraph(llm, v, quality_review=False)
        self.assertEqual(len(llm.prompts), 1)
        self.assertIn("కాళికా అష్టకం", v.translation)
        self.assertIn("అనువాదం0", v.translation)

    def test_repetition_loop_trimmed_in_passthrough(self):
        llm = FakeLLM([])
        v = verse(TELUGU + "డు" * 200, language="telugu")
        translate_paragraph(llm, v, quality_review=False)
        self.assertFalse(has_repetition_loop(v.translation))
        self.assertLess(len(v.translation), len(TELUGU) + 30)


class ChunkAndLengthTests(unittest.TestCase):
    def test_long_english_chunked_and_capped(self):
        source = " ".join(
            f"Sentence number {i} explains patience kindness and "
            f"steady daily practice for everyone listening."
            for i in range(30))
        llm = FakeLLM([" ".join(f"పదం{i}" for i in range(45)) + "."] * 10)
        v = verse(source)
        translate_paragraph(llm, v, quality_review=False)
        self.assertGreaterEqual(len(llm.prompts), 3)
        self.assertTrue(all(k["max_tokens"] <= 800 for k in llm.kwargs))
        self.assertEqual(v.status, "done")

    def test_short_then_long_rejected_then_good(self):
        source = " ".join(f"word{i}" for i in range(60)) + "."
        llm = FakeLLM(["ఒకటి రెండు మూడు.",
                       " ".join(f"పదం{i}" for i in range(300)) + ".",
                       " ".join(f"పదం{i}" for i in range(55)) + "."])
        v = verse(source)
        translate_paragraph(llm, v, quality_review=False)
        self.assertEqual(len(llm.prompts), 3)
        self.assertIn("too short", llm.prompts[1])
        self.assertIn("too long", llm.prompts[2])
        self.assertEqual(len(v.translation.split()), 55)

    def test_best_effort_flagged_not_failed(self):
        source = " ".join(f"word{i}" for i in range(60)) + "."
        llm = FakeLLM(["ఒకటి రెండు మూడు."] * 30)
        v = verse(source)
        translate_paragraph(llm, v, quality_review=False)
        self.assertEqual(v.status, "done")
        self.assertIn("translation length implausible",
                      quality_flags(v))

    def test_repetition_output_rejected(self):
        source = " ".join(f"word{i}" for i in range(40)) + "."
        llm = FakeLLM(["డు" * 200, " ".join(f"పదం{i}" for i in range(40)) + "."])
        v = verse(source)
        translate_paragraph(llm, v, quality_review=False)
        self.assertFalse(has_repetition_loop(v.translation))


class YouTubeSanityTests(unittest.TestCase):
    def test_chrome_title_cleaned(self):
        self.assertEqual(
            clean_youtube_title(
                "Skip navigation Create 1 Avatar image Kalika Ashtakam"),
            "Kalika Ashtakam")

    def test_telugu_title_language_hint(self):
        self.assertEqual(metadata_language_hint({
            "title": "Kalika Ashtakam In Telugu With Lyrics And Meaning",
            "description": "", "channel": "Mulika Shakti"}), "telugu")

    def test_telugu_title_beats_stored_ta_metadata(self):
        # Sarat's stored job: metadata checkpoint language ta, title
        # says Telugu.  The title must win on every Resume.
        self.assertEqual(metadata_language_hint({
            "title": "Kalika Ashtakam In Telugu With Lyrics And Meaning",
            "description": "", "channel": "Mulika Shakti",
            "language": "ta"}), "telugu")
        self.assertEqual(metadata_language_hint({
            "title": "Some video", "language": "ta"}), "tamil")

    def test_tamil_script_is_never_telugu_passthrough(self):
        tamil = "காளிகா அஷ்டகம் தெலுங்கில் பாடும் பக்தி பாடல் இது. " * 6
        self.assertFalse(is_telugu_text(tamil, "telugu"))
        self.assertTrue(is_telugu_text(TELUGU, "tamil"))

    def test_build_marker_in_web_ui(self):
        self.assertIn(APP_BUILD, INDEX_HTML)
        self.assertIn("Telugu Book build", INDEX_HTML)

    def test_repetition_segment_trimmed_and_nospeech_dropped(self):
        segments = normalize_segments([
            {"start": 0, "end": 30, "text": "డు" * 150},
            {"start": 30, "end": 60, "text": "music noise here",
             "no_speech_prob": 0.95, "avg_logprob": -2.0},
            {"start": 60, "end": 90, "text": TELUGU},
        ])
        self.assertEqual(len(segments), 1)
        self.assertIn("కాళికా", segments[0]["text"])

    def test_trim_repetition_keeps_prefix(self):
        self.assertTrue(trim_repetition("మొదలు " + "డు" * 100)
                        .startswith("మొదలు"))


# --- Resume repair through the pipeline (fake YouTube) ------------------
VIDEO_ID = "dQw4w9WgXcQ"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"
READY = {"yt_dlp": True, "ffmpeg": True, "engines": ["faster-whisper"],
         "engine": "faster-whisper", "audio_ready": True,
         "captions_ready": True, "setup_hint": "setup",
         "apple_silicon": True}


class FakeClient:
    available = True
    language = ""

    def extract_info(self, url, playlist=False, max_videos=20, flat=False):
        return {"id": VIDEO_ID,
                "title": "Kalika Ashtakam In Telugu With Lyrics",
                "channel": "Mulika Shakti", "upload_date": "20260102",
                "duration": 600, "description": "", "chapters": [],
                "subtitles": {}, "automatic_captions": {},
                "language": self.language}

    def download_audio(self, meta, dest_dir, progress=None,
                       cancel_event=None):
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "audio.m4a"
        path.write_bytes(b"fake-audio")
        return path


class FakeTranscriber:
    engine = "faster-whisper"
    model = "small"

    def __init__(self):
        self.calls = []

    def transcribe(self, audio_path, language_code, offset=0.0):
        self.calls.append(language_code)
        if language_code == "ta":
            tamil = "காளிகா அஷ்டகம் தெலுங்கில் பாடும் பக்தி பாடல். " * 30
            return {"segments": [{"start": 0, "end": 540,
                                  "text": tamil}], "language": "ta"}
        # Whisper mis-detects Tamil; transcript itself is Telugu.
        return {"segments": [{"start": 0, "end": 540, "text": TELUGU * 3}],
                "language": "ta"}


def fake_ffmpeg(command):
    pattern = command[-1]
    path = Path(pattern.replace("%04d", "0000"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"wav")

    class Result:
        returncode = 0
        stderr = ""
    return Result()


class ResumeRepairTests(unittest.TestCase):
    def _run(self, tmp, llm, transcriber, title="", logs=None,
             client_language=""):
        root = Path(tmp)
        config = Config(youtube_url=VIDEO_URL, output_dir=root / "output",
                        title=title, source_language="auto",
                        images=False, workers=1)
        client = FakeClient()
        client.language = client_language
        config.youtube_client = client
        config.youtube_transcriber = transcriber
        config.youtube_setup_status = READY
        config.youtube_ffmpeg = "ffmpeg"
        config.youtube_ffmpeg_runner = fake_ffmpeg
        captured = {}

        def fake_build(chapters, verses, path, *args, **kwargs):
            captured.update(verses=verses, args=args, kwargs=kwargs)
            Path(path).write_bytes(b"fake-docx")

        with mock.patch.object(pipeline, "build_docx", fake_build), \
                mock.patch.object(pipeline, "convert_docx_to_pdf",
                                  lambda *a, **k: None), \
                mock.patch.object(pipeline, "pdf_outline_pages",
                                  lambda _p: {}):
            report = pipeline.run_pipeline(
                config, llm=llm,
                progress_callback=(logs.append if logs is not None
                                   else None))
        return report, captured, root

    def test_telugu_youtube_passthrough_and_resume_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            transcriber = FakeTranscriber()
            llm = FakeLLM(["పరిచయం " + " ".join(["తెలుగు"] * 40)] * 5)
            report, captured, root = self._run(
                tmp, llm, transcriber,
                title="Skip navigation Create 1 Avatar image Kalika")
            self.assertEqual(report["source_language"], "telugu")
            self.assertEqual(report["failed_verses"], 0)
            self.assertEqual(transcriber.calls, ["te"])  # title hint
            self.assertIn("Kalika Ashtakam", report["title"])
            self.assertNotIn("Skip navigation", report["title"])
            for v in captured["verses"]:
                self.assertIn("కాళికా అష్టకం", v.translation)
            # Corrupt one paragraph checkpoint like the real job, Resume.
            verse_files = sorted(
                (root / "output" / ".checkpoint-telugu-book" / "verses").glob("*.json"))
            self.assertTrue(verse_files)
            data = json.loads(verse_files[0].read_text(encoding="utf-8"))
            data["translation"] = "ఒకటి"
            data["status"] = "failed"
            verse_files[0].write_text(json.dumps(data, ensure_ascii=False),
                                      encoding="utf-8")
            llm2 = FakeLLM(["పరిచయం " + " ".join(["తెలుగు"] * 40)] * 5)
            report2, captured2, _ = self._run(tmp, llm2, transcriber)
            self.assertEqual(report2["failed_verses"], 0)
            self.assertEqual(len(transcriber.calls), 1)  # transcript reused
            for v in captured2["verses"]:
                self.assertIn("కాళికా అష్టకం", v.translation)


    def test_stored_ta_resume_retranscribes_and_repairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            transcriber = FakeTranscriber()
            logs = []
            llm = FakeLLM(["పరిచయం " + " ".join(["తెలుగు"] * 40)] * 5)
            report, _captured, root = self._run(
                tmp, llm, transcriber, logs=logs, client_language="ta")
            self.assertEqual(transcriber.calls, ["te"])
            self.assertEqual(report["source_language"], "telugu")
            self.assertEqual(report["build"], APP_BUILD)
            self.assertTrue(logs and BUILD_LOG_LINE in logs[0], logs[:2])
            # Corrupt checkpoints exactly like Sarat's stored job:
            # Tamil-script transcript chunk, implausible failed
            # paragraph labelled ta, Tamil-mentioning introduction.
            checkpoint = root / "output" / ".checkpoint-telugu-book"
            chunk_files = sorted(
                (checkpoint / "youtube").rglob("transcript-chunk-*.json"))
            self.assertTrue(chunk_files)
            for chunk_file in chunk_files:
                data = json.loads(chunk_file.read_text(encoding="utf-8"))
                data["language"] = "ta"
                data["segments"] = [{
                    "start": 0, "end": 540,
                    "text": "காளிகா அஷ்டகம் தெலுங்கில் பாடும் பாடல். " * 30}]
                chunk_file.write_text(
                    json.dumps(data, ensure_ascii=False), encoding="utf-8")
            verse_files = sorted((checkpoint / "verses").glob("*.json"))
            data = json.loads(verse_files[0].read_text(encoding="utf-8"))
            data.update(translation="ఒకటి", status="failed",
                        source_language="ta")
            verse_files[0].write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8")
            intro_file = checkpoint / "introduction.json"
            intro = json.loads(intro_file.read_text(encoding="utf-8"))
            intro["text"] = "ఇది తమిళ మూలం నుండి అనువదించబడింది."
            intro_file.write_text(
                json.dumps(intro, ensure_ascii=False), encoding="utf-8")
            logs2 = []
            llm2 = FakeLLM(["కొత్త పరిచయం " + " ".join(["తెలుగు"] * 40)] * 5)
            report2, captured2, _ = self._run(
                tmp, llm2, transcriber, logs=logs2,
                client_language="ta")
            # Bad Tamil chunk re-transcribed with te hint, not reused.
            self.assertEqual(transcriber.calls, ["te", "te"])
            self.assertEqual(report2["source_language"], "telugu")
            self.assertEqual(report2["failed_verses"], 0)
            self.assertTrue(any("transcript repair" in line
                                for line in logs2), logs2)
            self.assertTrue(any("introduction regenerated" in line
                                for line in logs2), logs2)
            for v in captured2["verses"]:
                self.assertIn("కాళికా అష్టకం", v.translation)
                self.assertNotIn("காளிகா", v.translation)


if __name__ == "__main__":
    unittest.main()
