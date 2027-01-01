"""YouTube video/playlist -> Telugu book: URL validation, fake
yt-dlp/transcriber pipeline, chapters/paragraphs/timestamps, Resume
reuse, sample mode, captions fast path, Web UI/roles/pre-check.
No network and no real Whisper/yt-dlp are used."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline
from telugu_book.config import Config
from telugu_book.docx_book import build_docx
from telugu_book.epub_book import write_epub
from telugu_book.models import Chapter, Verse
from telugu_book.precheck import analyze_youtube_metadata
from telugu_book.roles import can as role_can
from telugu_book.web import (INDEX_HTML, JobManager, _config_from_options,
                             _options_from, health, parse_progress)
from telugu_book.youtube import (YouTubeError, choose_caption_language,
                                load_youtube_book, parse_captions,
                                parse_youtube_url, plain_youtube_error,
                                segment_youtube, youtube_setup_status)

VIDEO_ID = "dQw4w9WgXcQ"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"
READY_STATUS = {
    "yt_dlp": True, "yt_dlp_detail": "fake", "ffmpeg": True,
    "ffmpeg_detail": "fake", "engines": ["faster-whisper"],
    "engine": "faster-whisper", "audio_ready": True,
    "captions_ready": True, "setup_hint": "setup", "apple_silicon": True,
}


def metadata(video_id=VIDEO_ID, title="River Talk", duration=1200,
             chapters=None, subtitles=None, automatic=None):
    return {
        "id": video_id, "title": title, "channel": "Test Channel",
        "uploader": "Test Channel", "upload_date": "20260102",
        "duration": duration, "description": "A talk.",
        "chapters": chapters or [],
        "subtitles": subtitles or {},
        "automatic_captions": automatic or {},
        "language": "en",
    }


class FakeClient:
    available = True

    def __init__(self, videos=None, playlist_entries=None, errors=None):
        self.videos = videos or {VIDEO_ID: metadata()}
        self.playlist_entries = playlist_entries or []
        self.errors = errors or {}
        self.extract_calls = []
        self.audio_calls = []
        self.caption_calls = []

    def extract_info(self, url, playlist=False, max_videos=20, flat=False):
        self.extract_calls.append(url)
        if playlist:
            return {"id": "PL1234567890abcdef", "title": "Talk Playlist",
                    "channel": "Test Channel",
                    "entries": self.playlist_entries}
        video_id = url.rsplit("v=", 1)[-1]
        if video_id in self.errors:
            raise YouTubeError(self.errors[video_id])
        return self.videos[video_id]

    def download_audio(self, meta, dest_dir, progress=None,
                       cancel_event=None):
        self.audio_calls.append(meta["id"])
        if progress:
            progress(50)
            progress(100)
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "audio.m4a"
        path.write_bytes(b"fake-audio-" + meta["id"].encode())
        return path

    def download_captions(self, meta, dest_dir, language_code,
                          cancel_event=None):
        self.caption_calls.append((meta["id"], language_code))
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / f"captions.{language_code}.vtt"
        path.write_text(
            "WEBVTT\n\n00:00.000 --> 00:30.000\n"
            "Welcome to the river talk everyone.\n\n"
            "00:30.000 --> 01:00.000\n"
            "The river teaches patience and flow.\n",
            encoding="utf-8")
        return path


class FakeTranscriber:
    engine = "faster-whisper"
    model = "small"

    def __init__(self, language="en"):
        self.calls = []
        self.language = language

    def transcribe(self, audio_path, language_code, offset=0.0):
        self.calls.append((str(audio_path), language_code, offset))
        marker = f"chunk{int(offset // 600)}"
        text = (f"The {marker} teaching explains patience, kindness "
                f"and steady practice in daily life. " * 12).strip()
        return {"segments": [{"start": offset, "end": offset + 540,
                              "text": text}],
                "language": self.language}


def fake_ffmpeg_runner(chunk_count):
    def runner(command):
        pattern = command[-1]
        for index in range(chunk_count):
            Path(pattern.replace("%04d", f"{index:04d}")).write_bytes(
                b"wav")
        return mock.Mock(returncode=0, stderr="")
    return runner


def load(tmp, client=None, transcriber=None, **kwargs):
    kwargs.setdefault("status", READY_STATUS)
    kwargs.setdefault("ffmpeg", "ffmpeg")
    kwargs.setdefault("runner", fake_ffmpeg_runner(2))
    kwargs.setdefault("log", lambda message: None)
    return load_youtube_book(
        kwargs.pop("url", VIDEO_URL), Path(tmp) / "youtube",
        client=client or FakeClient(),
        transcriber=transcriber or FakeTranscriber(), **kwargs)


class UrlTests(unittest.TestCase):
    def test_valid_forms(self):
        for url in (
                VIDEO_URL + "&t=42s",
                f"https://youtu.be/{VIDEO_ID}?si=x",
                f"https://www.youtube.com/shorts/{VIDEO_ID}",
                f"https://www.youtube.com/live/{VIDEO_ID}",
                f"https://www.youtube.com/embed/{VIDEO_ID}",
                f"https://m.youtube.com/watch?v={VIDEO_ID}"):
            ref = parse_youtube_url(url)
            self.assertEqual(ref.kind, "video", url)
            self.assertEqual(ref.video_id, VIDEO_ID)
            self.assertEqual(ref.canonical_url, VIDEO_URL)
        ref = parse_youtube_url(
            "https://www.youtube.com/playlist?list=PL1234567890abcdef")
        self.assertEqual(ref.kind, "playlist")
        # Watch + playlist = the single video the user pasted.
        ref = parse_youtube_url(VIDEO_URL + "&list=PL1234567890abcdef")
        self.assertEqual(ref.kind, "video")

    def test_rejects_non_youtube_private_and_bad_ids(self):
        for url in (
                f"https://example.com/watch?v={VIDEO_ID}",
                f"https://youtube.com.evil.com/watch?v={VIDEO_ID}",
                f"https://192.168.1.5/watch?v={VIDEO_ID}",
                f"https://127.0.0.1/watch?v={VIDEO_ID}",
                f"https://user:pass@www.youtube.com/watch?v={VIDEO_ID}",
                "javascript:alert(1)",
                "https://www.youtube.com/watch?v=short",
                "https://www.youtube.com/feed/subscriptions", ""):
            with self.assertRaises(YouTubeError, msg=url):
                parse_youtube_url(url)

    def test_plain_errors(self):
        self.assertIn("private", plain_youtube_error("Private video"))
        self.assertIn("age-restricted",
                      plain_youtube_error("Sign in to confirm your age"))
        self.assertIn("No downloadable audio",
                      plain_youtube_error("no suitable format"))
        self.assertIn("members-only",
                      plain_youtube_error("This is a members-only video"))


class SetupAndCaptionTests(unittest.TestCase):
    def test_setup_detection_prefers_mlx_on_apple_silicon(self):
        status = youtube_setup_status(
            which=lambda name: f"/opt/{name}",
            find_spec=lambda name: object()
            if name in {"yt_dlp", "mlx_whisper", "faster_whisper"}
            else None,
            system="Darwin", machine="arm64")
        self.assertTrue(status["audio_ready"])
        self.assertEqual(status["engine"], "mlx-whisper")
        missing = youtube_setup_status(
            which=lambda name: None, find_spec=lambda name: None,
            system="Darwin", machine="arm64")
        self.assertFalse(missing["audio_ready"])
        self.assertIn("Install YouTube tools", missing["setup_hint"])
        self.assertIn("Resume the same YouTube job",
                      missing["setup_hint"])

    def test_caption_choice_and_parse(self):
        meta = {"subtitle_languages": ["hi", "en"],
                "automatic_caption_languages": ["te"],
                "language": "en"}
        self.assertEqual(choose_caption_language(meta, "english"),
                         ("en", False))
        self.assertEqual(choose_caption_language(meta, "telugu"),
                         ("te", True))
        self.assertIsNone(choose_caption_language(meta, "sanskrit"))
        segments = parse_captions(
            "WEBVTT\n\n00:00.000 --> 00:04.000\nHello &amp; welcome\n\n"
            "00:04.000 --> 00:08.000\nHello &amp; welcome everyone\n")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["text"], "Hello & welcome everyone")
        self.assertEqual(segments[0]["end"], 8.0)


class LoadTests(unittest.TestCase):
    def test_audio_default_and_resume_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(videos={VIDEO_ID: metadata(
                subtitles={"en": []})})
            transcriber = FakeTranscriber()
            data = load(tmp, client, transcriber)
            self.assertEqual(data["transcript_source"], "audio")
            self.assertEqual(client.audio_calls, [VIDEO_ID])
            self.assertEqual(client.caption_calls, [])
            self.assertEqual(len(transcriber.calls), 2)
            self.assertEqual(data["detected_language"], "english")
            self.assertIn("[00:00]", data["text"])
            self.assertIn("Test Channel", data["source_note"])
            # Resume: metadata/audio/transcript checkpoints reused.
            again = load(tmp, client, transcriber)
            self.assertEqual(client.audio_calls, [VIDEO_ID])
            self.assertEqual(len(transcriber.calls), 2)
            self.assertEqual(again["videos"][0]["segments"],
                             data["videos"][0]["segments"])

    def test_captions_fast_path_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(videos={VIDEO_ID: metadata(
                subtitles={"en": []})})
            data = load(tmp, client, use_captions=True,
                        source_language="english")
            self.assertEqual(data["transcript_source"], "captions")
            self.assertEqual(client.audio_calls, [])
            self.assertEqual(client.caption_calls, [(VIDEO_ID, "en")])
            self.assertIn("river talk", data["text"])

    def test_sample_then_full_reuses_sample_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, transcriber = FakeClient(), FakeTranscriber()
            sample = load(tmp, client, transcriber, sample_mode=True,
                          sample_minutes=10)
            self.assertEqual(len(transcriber.calls), 1)
            self.assertTrue(all(
                s["start"] < 600
                for s in sample["videos"][0]["segments"]))
            full = load(tmp, client, transcriber)
            # Only the remaining chunk is transcribed on Resume.
            self.assertEqual(len(transcriber.calls), 2)
            self.assertEqual(len(full["videos"][0]["segments"]), 2)

    def test_playlist_cap_and_failed_video_gap(self):
        ids = ["AAAAAAAAAAA", "BBBBBBBBBBB", "CCCCCCCCCCC"]
        entries = [metadata(i, title=f"Talk {i}") for i in ids]
        videos = {i: metadata(i, title=f"Talk {i}") for i in ids}
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(
                videos=videos, playlist_entries=entries,
                errors={ids[1]: "Private video"})
            data = load(
                tmp, client,
                url="https://www.youtube.com/playlist"
                    "?list=PL1234567890abcdef",
                max_videos=3, runner=fake_ffmpeg_runner(2))
            self.assertEqual(len(data["videos"]), 3)
            self.assertEqual(len(data["failures"]), 1)
            chapters, verses = segment_youtube(data, "english")
            self.assertEqual(len(chapters), 3)
            self.assertTrue(any(v.is_unreadable for v in verses))
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(videos=videos,
                                playlist_entries=entries)
            data = load(
                tmp, client,
                url="https://www.youtube.com/playlist"
                    "?list=PL1234567890abcdef",
                max_videos=2)
            self.assertEqual(len(data["videos"]), 2)
            self.assertTrue(data["playlist"]["truncated"])


class SegmentationTests(unittest.TestCase):
    def test_youtube_chapters_paragraphs_timestamps(self):
        segments = [
            {"start": i * 60, "end": i * 60 + 55,
             "text": (f"Sentence {i} about the river and patience. "
                      * 10).strip()}
            for i in range(20)]
        data = {"kind": "video", "videos": [{
            "metadata": {
                "title": "Talk", "duration": 1200,
                "url": VIDEO_URL,
                "chapters": [
                    {"start": 0, "end": 600, "title": "Introduction"},
                    {"start": 600, "end": 1200, "title": "Practice"}]},
            "segments": segments}]}
        chapters, verses = segment_youtube(data, "english")
        self.assertEqual([c.title_source for c in chapters],
                         ["Introduction", "Practice"])
        self.assertEqual(chapters[1].timestamp_label, "10:00")
        self.assertTrue(all(v.kind == "paragraph" for v in verses))
        self.assertEqual(verses[0].timestamp_label, "00:00")
        self.assertIn("&t=0s", verses[0].source_url)

    def test_time_sections_without_chapters(self):
        segments = [{"start": 0, "end": 500,
                     "text": "Opening teaching. " * 30},
                    {"start": 700, "end": 1100,
                     "text": "Later teaching. " * 30}]
        data = {"kind": "video", "videos": [{
            "metadata": {"title": "Talk", "duration": 1200,
                         "url": VIDEO_URL, "chapters": []},
            "segments": segments}]}
        chapters, verses = segment_youtube(data, "english",
                                           section_minutes=10)
        self.assertEqual(len(chapters), 2)
        self.assertIn("Section 1 (00:00–10:00)",
                      chapters[0].title_source)
        self.assertEqual(verses[-1].timestamp_label, "11:40")


class FakeLLM:
    total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

    def __init__(self):
        self.prompts = []

    def generate(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        if "chapter heading" in prompt:
            return "అధ్యాయం"
        if "strict" in prompt and "editor" in prompt:
            return prompt.split("Draft Telugu translation:")[-1].strip()
        return " ".join(f"పదం{i}" for i in range(24)) + "."


def run_pipeline_youtube(tmp, llm, sample=False):
    root = Path(tmp)
    config = Config(
        youtube_url=VIDEO_URL, output_dir=root / "output",
        title="River Talk", source_language="auto", images=False,
        workers=1, sample_mode=sample, youtube_sample_minutes=10,
        youtube_show_timestamps=True)
    config.youtube_client = FakeClient()
    config.youtube_transcriber = FakeTranscriber()
    config.youtube_setup_status = READY_STATUS
    config.youtube_ffmpeg = "ffmpeg"
    config.youtube_ffmpeg_runner = fake_ffmpeg_runner(2)
    captured = {}

    def fake_build(chapters, verses, path, *args, **kwargs):
        captured.update(chapters=chapters, verses=verses, kwargs=kwargs)
        Path(path).write_bytes(b"fake-docx")

    with mock.patch.object(pipeline, "build_docx", fake_build), \
            mock.patch.object(pipeline, "convert_docx_to_pdf",
                              lambda *a, **k: None), \
            mock.patch.object(pipeline, "pdf_outline_pages",
                              lambda _p: {}):
        report = pipeline.run_pipeline(config, llm=llm)
    return report, captured, root


class PipelineTests(unittest.TestCase):
    def test_pipeline_book_report_and_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, captured, root = run_pipeline_youtube(tmp, FakeLLM())
            self.assertEqual(report["source_type"], "youtube")
            self.assertEqual(report["youtube_url"], VIDEO_URL)
            self.assertEqual(report["pages_processed"], [])
            self.assertEqual(report["source_language"], "english")
            self.assertGreater(report["paragraphs_found"], 0)
            self.assertTrue(captured["kwargs"]["prose"])
            self.assertTrue(captured["kwargs"]["show_timestamps"])
            self.assertTrue(all(v.translation
                                for v in captured["verses"]))
            self.assertTrue((root / "output"
                             / "youtube-transcript.txt").exists())
            meta = json.loads((root / "output"
                               / "youtube-metadata.json").read_text(
                                   encoding="utf-8"))
            self.assertEqual(meta["videos"][0]["channel"],
                             "Test Channel")

    def test_sample_translation_reused_on_full_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            llm = FakeLLM()
            sample_report, _c, _r = run_pipeline_youtube(
                tmp, llm, sample=True)
            sample_calls = len(llm.prompts)
            self.assertGreater(sample_calls, 0)
            full_report, captured, _r = run_pipeline_youtube(tmp, llm)
            self.assertGreater(full_report["paragraphs_found"],
                               sample_report["paragraphs_found"])
            new_prompts = llm.prompts[sample_calls:]
            # The sample paragraph (chunk0) is not retranslated.
            self.assertFalse(any("chunk0" in p for p in new_prompts),
                             new_prompts)
            self.assertTrue(any("chunk1" in p for p in new_prompts))


class BookRenderingTests(unittest.TestCase):
    def test_docx_epub_timestamps(self):
        chapter = Chapter(index=1, title_devanagari="Intro",
                          title_telugu="పరిచయం", title_source="Intro",
                          title_translation="పరిచయం")
        verse = Verse(
            id="v000001", global_index=1, chapter_index=1, number="1",
            devanagari="Welcome.", source_text="Welcome.",
            translation="స్వాగతం.", telugu="స్వాగతం.",
            source_language="english", kind="paragraph",
            timestamp_start=60, timestamp_label="01:00",
            status="done")
        with tempfile.TemporaryDirectory() as tmp:
            docx = Path(tmp) / "book.docx"
            build_docx([chapter], [verse], docx, "Talk", prose=True,
                       show_timestamps=True, source_language="english")
            with zipfile.ZipFile(docx) as archive:
                xml = archive.read("word/document.xml").decode("utf-8")
            self.assertIn("[01:00]", xml)
            epub = write_epub([chapter], [verse], Path(tmp) / "book.epub",
                              title="Talk", prose=True,
                              show_timestamps=True,
                              source_language="english")
            with zipfile.ZipFile(epub) as archive:
                text = "".join(
                    archive.read(name).decode("utf-8", "replace")
                    for name in archive.namelist()
                    if name.endswith((".xhtml", ".html")))
            self.assertIn("[01:00]", text)


class WebTests(unittest.TestCase):
    def test_options_and_config(self):
        options = _options_from({
            "source_language": "auto", "sample": True,
            "youtube_transcription_model": "small",
            "youtube_use_captions": True, "youtube_max_videos": 5})
        self.assertEqual(options["youtube_transcription_model"], "small")
        self.assertTrue(options["youtube_use_captions"])
        with self.assertRaises(ValueError):
            _options_from({"youtube_transcription_model": "huge"})
        with tempfile.TemporaryDirectory() as tmp:
            job = {"source_type": "youtube", "source_url": VIDEO_URL,
                   "title": "Talk", "options": options}
            config = _config_from_options(job, Path(tmp))
            self.assertTrue(config.is_youtube)
            self.assertTrue(config.is_prose)
            self.assertTrue(config.sample_mode)
            self.assertIsNone(config.pages)
            # Title comes from video metadata, not the job placeholder.
            self.assertIsNone(config.title)
            self.assertEqual(config.youtube_max_videos, 5)

    def test_job_process_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            seen = {}

            def runner(config, progress_callback=None):
                seen["youtube_url"] = config.youtube_url
                seen["sample_mode"] = config.sample_mode
                seen["cancel_event"] = config.cancel_event
                progress_callback("Transcribing YouTube audio: 50%")
                return {"title": "River Talk", "verses_found": 2}

            manager = JobManager(Path(tmp), pipeline_runner=runner,
                                 auto_start_queue=False)
            job = manager.create_job(
                _options_from({"sample": True, "model": "gemma4:31b"}),
                {"type": "youtube", "url": VIDEO_URL, "name": VIDEO_URL,
                 "title": "Talk"})
            manager._process(job, None)
            self.assertEqual(job["status"], "done")
            self.assertEqual(job["title"], "River Talk")
            self.assertEqual(seen["youtube_url"], VIDEO_URL)
            self.assertTrue(seen["sample_mode"])
            self.assertIsNotNone(seen["cancel_event"])
            # Stop a running YouTube job sets its cooperative event.
            job["status"] = "running"
            manager.stop(job)
            self.assertTrue(seen["cancel_event"].is_set())

    def test_precheck_progress_health_roles_ui(self):
        analysis = analyze_youtube_metadata(
            {"kind": "video", "title": "Talk", "videos": [{
                "id": VIDEO_ID, "title": "Talk", "channel": "C",
                "duration": 3600,
                "chapters": [{"start": 0, "title": "Intro"}],
                "subtitle_languages": ["en"],
                "automatic_caption_languages": []}]},
            model="gemma4:31b", workers=4, status=READY_STATUS)
        self.assertTrue(analysis["ok"])
        self.assertEqual(analysis["duration_label"], "1:00:00")
        self.assertGreater(analysis["estimated_paragraphs"], 0)
        self.assertGreater(analysis["total_minutes_likely"], 0)
        self.assertEqual(parse_progress("Fetching YouTube audio: 50%"),
                         ("download", 6.0))
        self.assertEqual(
            parse_progress("Transcribing YouTube audio: 50%")[0],
            "transcription")
        with mock.patch("telugu_book.web.youtube_setup_status",
                        return_value=READY_STATUS):
            checks = health()["checks"]
        yt_checks = [c for c in checks if "YouTube" in c["label"]]
        self.assertEqual(len(yt_checks), 3)
        self.assertTrue(all(c["optional"] for c in yt_checks))
        self.assertFalse(role_can("viewer", "create"))
        self.assertFalse(role_can("viewer", "start"))
        for text in ("YouTube URL", "youtubePane", "youtubeUrl",
                     "Use YouTube captions if available (fast path)",
                     "Large v3 Turbo", "Sample minutes",
                     "Maximum playlist videos", "Show timestamps",
                     "/api/precheck/youtube"):
            self.assertIn(text, INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
