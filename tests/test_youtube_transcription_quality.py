"""YouTube transcription quality: forced language, initial prompt,
engine options, garbled-chunk Resume repair, constrained cleanup."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline
from telugu_book.config import Config
from telugu_book.generation import translate_paragraph
from telugu_book.models import Verse
from telugu_book.prose_text import (clean_telugu_transcript,
                                    garbled_transcript_issue)
from telugu_book.web import INDEX_HTML
from telugu_book.youtube import (LocalTranscriber, build_initial_prompt,
                                normalize_segments)

TELUGU = ("కాళికా అష్టకం తెలుగులో అర్థంతో పాడే భక్తి గీతం ఇది. "
          "అమ్మవారి కృప కోసం భక్తులు ఈ స్తోత్రాన్ని పఠిస్తారు. ") * 4
GARBLED = ("ఇరోజ విడ్యాలు మను సరి కాలి కాస్టకం గురంచి తిలిసుకుంను "
           "ఇయ� విడు చివరలు శершంకరలు ak им medium లారసి లారషి "
           "కానపతి సంమంచను సతోతరలా చాలా వంతలి కాని బరింపరాని "
           "కష్టా ల్ని కూడా చాలా దేలికా నిరమూవలించగలదు అంతడి దివ్యము")


def verse(source, language="telugu"):
    return Verse(id="v000001", global_index=1, chapter_index=1,
                 number="1", devanagari=source, source_text=source,
                 source_language=language, kind="paragraph")


class FakeLLM:
    total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else TELUGU


class PromptAndEngineTests(unittest.TestCase):
    def test_initial_prompt_language_title_channel_only(self):
        prompt = build_initial_prompt(
            {"title": "Kalika Ashtakam In Telugu With Lyrics And Meaning",
             "channel": "Mulika Shakti"}, "te")
        self.assertIn("తెలుగు", prompt)
        self.assertIn("Kalika Ashtakam", prompt)
        self.assertIn("Mulika Shakti", prompt)
        self.assertLessEqual(len(prompt), 240)

    def _engine(self, engine, module):
        transcriber = LocalTranscriber(
            engine, "large-v3", log=lambda *a: None,
            module_loader=lambda name: module)
        return transcriber.transcribe(
            Path("chunk.wav"), "te", offset=0.0,
            initial_prompt="తెలుగు prompt Kalika")

    def test_mlx_options_forced_language_prompt_temperature(self):
        calls = {}

        def transcribe(path, **kwargs):
            calls.update(kwargs)
            return {"segments": [{"start": 0, "end": 5, "text": TELUGU}],
                    "language": "te"}

        result = self._engine("mlx-whisper",
                              SimpleNamespace(transcribe=transcribe))
        self.assertEqual(calls["language"], "te")
        self.assertIn("Kalika", calls["initial_prompt"])
        self.assertEqual(calls["temperature"], 0.0)
        self.assertFalse(calls["condition_on_previous_text"])
        self.assertEqual(result["language"], "te")

    def test_faster_options_beam_and_prompt(self):
        calls = {}

        class Model:
            def transcribe(self, path, **kwargs):
                calls.update(kwargs)
                segment = SimpleNamespace(start=0, end=5, text=TELUGU)
                return [segment], SimpleNamespace(language="te")

        module = SimpleNamespace(WhisperModel=lambda *a, **k: Model())
        self._engine("faster-whisper", module)
        self.assertEqual(calls["language"], "te")
        self.assertEqual(calls["beam_size"], 5)
        self.assertEqual(calls["temperature"], 0.0)
        self.assertIn("Kalika", calls["initial_prompt"])
        self.assertIn("log_prob_threshold", calls)

    def test_openai_options_beam_and_prompt(self):
        calls = {}

        class Model:
            def transcribe(self, path, **kwargs):
                calls.update(kwargs)
                return {"segments": [{"start": 0, "end": 5,
                                      "text": TELUGU}],
                        "language": "te"}

        module = SimpleNamespace(load_model=lambda name: Model())
        self._engine("openai-whisper", module)
        self.assertEqual(calls["language"], "te")
        self.assertEqual(calls["beam_size"], 5)
        self.assertEqual(calls["temperature"], 0.0)
        self.assertIn("Kalika", calls["initial_prompt"])

    def test_default_model_large_v3_in_config_and_ui(self):
        self.assertEqual(Config().youtube_transcription_model, "large-v3")
        self.assertIn("recommended for Telugu/Indic", INDEX_HTML)
        self.assertIn("youtube_transcription_model:'large-v3'", INDEX_HTML)


class GarbledTests(unittest.TestCase):
    def test_garbled_detected_clean_passes(self):
        self.assertTrue(garbled_transcript_issue(GARBLED, "telugu"))
        self.assertEqual(garbled_transcript_issue(TELUGU, "telugu"), "")
        self.assertTrue(garbled_transcript_issue(
            TELUGU + "�" * 3, "telugu"))

    def test_mixed_script_and_replacement_stripped(self):
        cleaned = clean_telugu_transcript(GARBLED)
        self.assertNotIn("�", cleaned)
        self.assertNotIn("ш", cleaned)
        self.assertNotIn("им", cleaned)
        segments = normalize_segments(
            [{"start": 0, "end": 9, "text": GARBLED}])
        self.assertNotIn("�", segments[0]["text"])


class CleanupTests(unittest.TestCase):
    def test_constrained_cleanup_accepted_same_length(self):
        source = ("కాళికా అస్టకం తెలుగులో అర్థంతో పాడే భక్తి గీతం ఇది "
                  "అమ్మవారి కృప కోసం భక్తులు ఈ స్తోత్రాన్ని పటిస్తారు.")
        fixed = ("కాళికా అష్టకం తెలుగులో అర్థంతో పాడే భక్తి గీతం ఇది. "
                 "అమ్మవారి కృప కోసం భక్తులు ఈ స్తోత్రాన్ని పఠిస్తారు.")
        llm = FakeLLM([fixed])
        v = verse(source)
        translate_paragraph(llm, v, quality_review=False,
                            cleanup_transcript=True)
        self.assertEqual(v.translation, fixed)
        self.assertIn("Proofread", llm.prompts[0])

    def test_cleanup_bloat_or_rewrite_falls_back_to_original(self):
        llm = FakeLLM([" ".join(f"పదం{i}" for i in range(300))] * 5)
        v = verse(TELUGU)
        translate_paragraph(llm, v, quality_review=False,
                            cleanup_transcript=True)
        self.assertIn("కాళికా అష్టకం", v.translation)
        self.assertLess(len(v.translation.split()), 80)

    def test_cleanup_off_is_deterministic_passthrough(self):
        llm = FakeLLM([])
        v = verse(TELUGU)
        translate_paragraph(llm, v, quality_review=False,
                            cleanup_transcript=False)
        self.assertEqual(llm.prompts, [])


# --- Resume: garbled chunk re-transcribed, audio/images reused --------
VIDEO_ID = "dQw4w9WgXcQ"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"
READY = {"yt_dlp": True, "ffmpeg": True, "engines": ["mlx-whisper"],
         "engine": "mlx-whisper", "audio_ready": True,
         "captions_ready": True, "setup_hint": "setup",
         "apple_silicon": True}


class FakeClient:
    available = True

    def extract_info(self, url, playlist=False, max_videos=20, flat=False):
        return {"id": VIDEO_ID,
                "title": "Kalika Ashtakam In Telugu With Lyrics",
                "channel": "Mulika Shakti", "upload_date": "20260102",
                "duration": 600, "description": "", "chapters": [],
                "subtitles": {}, "automatic_captions": {}, "language": ""}

    def download_audio(self, meta, dest_dir, progress=None,
                       cancel_event=None):
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "audio.m4a"
        if not path.exists():
            path.write_bytes(b"fake-audio")
        return path


class FakeTranscriber:
    engine = "mlx-whisper"
    model = "large-v3"

    def __init__(self):
        self.calls = []

    def transcribe(self, audio_path, language_code, offset=0.0,
                   initial_prompt=None):
        self.calls.append((language_code, initial_prompt))
        return {"segments": [{"start": 0, "end": 540,
                              "text": TELUGU * 3}], "language": "te"}


def fake_ffmpeg(command):
    path = Path(command[-1].replace("%04d", "0000"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"wav")
    return SimpleNamespace(returncode=0, stderr="")


class ResumeGarbledTests(unittest.TestCase):
    def _run(self, tmp, llm, transcriber, logs):
        root = Path(tmp)
        config = Config(youtube_url=VIDEO_URL, output_dir=root / "output",
                        source_language="auto", images=False, workers=1)
        config.youtube_client = FakeClient()
        config.youtube_transcriber = transcriber
        config.youtube_setup_status = READY
        config.youtube_ffmpeg = "ffmpeg"
        config.youtube_ffmpeg_runner = fake_ffmpeg
        captured = {}

        def fake_build(chapters, verses, path, *args, **kwargs):
            captured["verses"] = verses
            Path(path).write_bytes(b"fake-docx")

        with mock.patch.object(pipeline, "build_docx", fake_build), \
                mock.patch.object(pipeline, "convert_docx_to_pdf",
                                  lambda *a, **k: None), \
                mock.patch.object(pipeline, "pdf_outline_pages",
                                  lambda _p: {}):
            report = pipeline.run_pipeline(
                config, llm=llm, progress_callback=logs.append)
        return report, captured, root

    def test_garbled_chunk_retranscribed_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            transcriber = FakeTranscriber()
            logs = []
            llm = FakeLLM([TELUGU] * 20)
            report, _c, root = self._run(tmp, llm, transcriber, logs)
            self.assertEqual(report["failed_verses"], 0)
            self.assertEqual(transcriber.calls[0][0], "te")
            self.assertIn("Kalika", transcriber.calls[0][1])
            self.assertTrue(any("transcription settings" in line
                                and "language=te" in line
                                for line in logs), logs)
            # Corrupt the chunk checkpoint like Sarat's garbled PDF.
            checkpoint = root / "output" / ".checkpoint-telugu-book"
            chunk_files = sorted(
                (checkpoint / "youtube").rglob("transcript-chunk-*.json"))
            self.assertTrue(chunk_files)
            for chunk_file in chunk_files:
                data = json.loads(chunk_file.read_text(encoding="utf-8"))
                data["segments"] = [{"start": 0, "end": 540,
                                     "text": GARBLED * 3}]
                chunk_file.write_text(
                    json.dumps(data, ensure_ascii=False),
                    encoding="utf-8")
            logs2 = []
            llm2 = FakeLLM([TELUGU] * 20)
            report2, captured2, _ = self._run(
                tmp, llm2, transcriber, logs2)
            self.assertEqual(len(transcriber.calls), 2)  # re-transcribed
            self.assertEqual(transcriber.calls[1][0], "te")
            self.assertTrue(any("looked garbled" in line
                                for line in logs2), logs2)
            self.assertEqual(report2["failed_verses"], 0)
            for v in captured2["verses"]:
                self.assertIn("కాళికా అష్టకం", v.translation)
                self.assertNotIn("�", v.translation)


if __name__ == "__main__":
    unittest.main()
