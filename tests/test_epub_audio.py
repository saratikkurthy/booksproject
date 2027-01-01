import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import audio
from telugu_book.audio import (
    TTSError,
    build_chapter_text,
    clean_narration_text,
    parse_say_voices,
    synthesize_chapter,
    tts_status,
)
from telugu_book.epub_book import write_epub
from telugu_book.models import Chapter, Verse, WordMeaning

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
SAY_VOICES_TELUGU = (
    "Alex                en_US    # Most people recognize me by my voice.\n"
    "Grandma (Telugu (India))  te_IN    # నమస్కారం\n"
    "Lekha               hi_IN    # नमस्ते\n"
)
SAY_VOICES_NO_TELUGU = (
    "Alex                en_US    # Most people recognize me by my voice.\n"
    "Lekha               hi_IN    # नमस्ते\n"
)


def make_book(tmp, **verse_kwargs):
    scene = Path(tmp) / "scene.png"
    scene.write_bytes(PNG_BYTES)
    chapters = [Chapter(index=1, title_devanagari="प्रथमोऽध्यायः",
                        title_telugu="మొదటి అధ్యాయం", subtitle_telugu="ఆరంభం"),
                Chapter(index=2, title_devanagari="", title_telugu="")]
    verses = [
        Verse(id="v000001", global_index=1, chapter_index=1, number="1",
              devanagari="धर्मक्षेत्रे कुरुक्षेत्रे", telugu="ధర్మక్షేత్రే కురుక్షేత్రే",
              pratipadartha=[WordMeaning("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో")],
              tatparyam="తాత్పర్య పాఠం <&> ఇది.", summary="వివరణ పాఠం.",
              bhavam="భావ పాఠం వివరంగా.", note="గమనిక పాఠం.",
              image_path=str(scene), image_caption="దృశ్యం & వివరణ",
              status="done", **verse_kwargs),
        Verse(id="v000002", global_index=2, chapter_index=2, number="1",
              devanagari="द्वितीयः", telugu="ద్వితీయః",
              tatparyam="రెండో అధ్యాయ తాత్పర్యం.", status="done"),
    ]
    return chapters, verses, scene


class EpubTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def build(self, **kwargs):
        chapters, verses, _scene = make_book(self.dir)
        out = self.dir / "book.epub"
        result = write_epub(chapters, verses, out,
                            title="పరీక్ష & గ్రంథం", subtitle="ఉపశీర్షిక",
                            **kwargs)
        self.assertEqual(result, out)
        return out

    def test_zip_structure_mimetype_first_stored(self):
        out = self.build()
        with zipfile.ZipFile(out) as archive:
            infos = archive.infolist()
            self.assertEqual(infos[0].filename, "mimetype")
            self.assertEqual(infos[0].compress_type, zipfile.ZIP_STORED)
            self.assertEqual(archive.read("mimetype"), b"application/epub+zip")
            names = set(archive.namelist())
        for expected in ("META-INF/container.xml", "OEBPS/content.opf",
                         "OEBPS/nav.xhtml", "OEBPS/style.css",
                         "OEBPS/cover.xhtml", "OEBPS/titlepage.xhtml",
                         "OEBPS/chapter-0001.xhtml", "OEBPS/chapter-0002.xhtml"):
            self.assertIn(expected, names)

    def test_xml_validity_manifest_and_spine(self):
        out = self.build(glossary_entries={"धर्मः": "ధర్మము"})
        ns = {"opf": "http://www.idpf.org/2007/opf",
              "dc": "http://purl.org/dc/elements/1.1/",
              "c": "urn:oasis:names:tc:opendocument:xmlns:container"}
        with zipfile.ZipFile(out) as archive:
            names = set(archive.namelist())
            container = ElementTree.fromstring(
                archive.read("META-INF/container.xml"))
            rootfile = container.find(".//c:rootfile", ns)
            self.assertEqual(rootfile.get("full-path"), "OEBPS/content.opf")
            opf = ElementTree.fromstring(archive.read("OEBPS/content.opf"))
            for name in names:
                if name.endswith((".xhtml", ".opf", ".xml")):
                    ElementTree.fromstring(archive.read(name))  # well-formed
        self.assertEqual(opf.get("version"), "3.0")
        self.assertEqual(opf.findtext(".//dc:title", namespaces=ns),
                         "పరీక్ష & గ్రంథం")
        self.assertEqual(opf.findtext(".//dc:language", namespaces=ns), "te")
        self.assertTrue(opf.findtext(".//dc:identifier", namespaces=ns))
        manifest = {item.get("id"): item
                    for item in opf.findall(".//opf:manifest/opf:item", ns)}
        for item in manifest.values():
            self.assertIn("OEBPS/" + item.get("href"), names)
        nav = [i for i in manifest.values() if i.get("properties") == "nav"]
        self.assertEqual(len(nav), 1)
        for ref in opf.findall(".//opf:spine/opf:itemref", ns):
            self.assertIn(ref.get("idref"), manifest)

    def test_nav_toc_and_chapter_content(self):
        out = self.build(introduction="పరిచయ పాఠం.")
        with zipfile.ZipFile(out) as archive:
            nav = archive.read("OEBPS/nav.xhtml").decode("utf-8")
            chapter = archive.read("OEBPS/chapter-0001.xhtml").decode("utf-8")
            titlepage = archive.read("OEBPS/titlepage.xhtml").decode("utf-8")
        self.assertIn('epub:type="toc"', nav)
        self.assertIn('href="chapter-0001.xhtml"', nav)
        self.assertIn('href="chapter-0002.xhtml"', nav)
        self.assertIn('href="introduction.xhtml"', nav)
        for text in ("धर्मक्षेत्रे कुरुक्षेत्रे", "ధర్మక్షేత్రే కురుక్షేత్రే",
                     "ప్రతిపదార్థం", "ధర్మక్షేత్రే = ధర్మక్షేత్రంలో",
                     "తాత్పర్యం", "వివరణ", "భావం", "గమనిక",
                     "భావ పాఠం వివరంగా."):
            self.assertIn(text, chapter)
        self.assertIn("&lt;&amp;&gt;", chapter)  # escaped, not raw markup
        self.assertIn("ముసాయిదా (draft)", titlepage)  # honest draft note

    def test_cover_scene_image_and_glossary_embedded(self):
        cover = self.dir / "cover.png"
        cover.write_bytes(PNG_BYTES)
        out = self.build(cover_image=str(cover),
                         glossary_entries=[("धर्मः", "ధర్మము"),
                                           {"term": "कर्म", "meaning": "కర్మ"}])
        with zipfile.ZipFile(out) as archive:
            names = archive.namelist()
            opf = archive.read("OEBPS/content.opf").decode("utf-8")
            cover_page = archive.read("OEBPS/cover.xhtml").decode("utf-8")
            glossary = archive.read("OEBPS/glossary.xhtml").decode("utf-8")
            chapter = archive.read("OEBPS/chapter-0001.xhtml").decode("utf-8")
        self.assertIn("OEBPS/images/cover.png", names)
        self.assertIn("OEBPS/images/scene-v000001.png", names)
        self.assertIn('properties="cover-image"', opf)
        self.assertIn('src="images/cover.png"', cover_page)
        self.assertIn('src="images/scene-v000001.png"', chapter)
        self.assertIn("దృశ్యం &amp; వివరణ", chapter)
        self.assertIn("<dt>धर्मः</dt><dd>ధర్మము</dd>", glossary)
        self.assertIn("<dt>कर्म</dt><dd>కర్మ</dd>", glossary)

    def test_missing_images_skipped_and_fonts_embedded(self):
        chapters, verses, _ = make_book(self.dir)
        verses[0].image_path = str(self.dir / "nope.png")
        out = self.dir / "book.epub"
        write_epub(chapters, verses, out, title="T",
                   cover_image=str(self.dir / "missing.jpg"))
        with zipfile.ZipFile(out) as archive:
            names = archive.namelist()
            css = archive.read("OEBPS/style.css").decode("utf-8")
        self.assertFalse(any("/images/" in n for n in names))
        # Bundled fonts ship in the repo, so they must be embedded.
        self.assertIn("OEBPS/fonts/NotoSerifTelugu-Regular.ttf", names)
        self.assertIn("@font-face", css)
        self.assertIn("fonts/NotoSerifTelugu-Regular.ttf", css)

    def test_prose_mode_and_unreadable_verse(self):
        chapters = [Chapter(index=1, title_devanagari="", title_telugu="",
                            title_translation="మొదటి భాగం")]
        verses = [
            Verse(id="p1", global_index=1, chapter_index=1, number="1",
                  devanagari="Original paragraph.", telugu="అనువాద పాఠం.",
                  source_text="Original paragraph.",
                  translation="అనువాద పాఠం.", source_language="english",
                  kind="paragraph", status="done"),
            Verse(id="p2", global_index=2, chapter_index=1, number="2",
                  devanagari="[verse text not readable in source]",
                  kind="unreadable", status="unreadable"),
        ]
        out = self.dir / "prose.epub"
        write_epub(chapters, verses, out, title="T", source_language="english")
        with zipfile.ZipFile(out) as archive:
            chapter = archive.read("OEBPS/chapter-0001.xhtml").decode("utf-8")
        self.assertIn("అనువాద పాఠం.", chapter)
        self.assertNotIn("Original paragraph.", chapter)
        self.assertIn("చదవలేకపోయాము", chapter)

    def test_alternate_call_shapes(self):
        chapters, verses, _ = make_book(self.dir)
        out = self.dir / "alt.epub"
        write_epub(chapters, out, verses=verses, title="T")
        self.assertTrue(out.is_file())
        paired = self.dir / "paired.epub"
        write_epub([(chapters[0], verses[:1])], paired, title="T")
        with zipfile.ZipFile(paired) as archive:
            self.assertIn("OEBPS/chapter-0001.xhtml", archive.namelist())
            self.assertNotIn("OEBPS/chapter-0002.xhtml", archive.namelist())


class NarrationTextTests(unittest.TestCase):
    def test_verse_fields_in_order_placeholders_stripped(self):
        chapters, verses, _ = make_book(tempfile.mkdtemp())
        verses.append(Verse(
            id="v3", global_index=3, chapter_index=1, number="2",
            devanagari="[verse text not readable in source]",
            kind="unreadable", status="unreadable"))
        text = build_chapter_text(chapters[0], verses)
        self.assertTrue(text.startswith("మొదటి అధ్యాయం — ఆరంభం."))
        self.assertNotIn("శ్లోకాలు", text)  # TOC count not read aloud
        self.assertIn("శ్లోకం ౧.౧.", text)
        self.assertLess(text.index("తాత్పర్య పాఠం"), text.index("వివరణ పాఠం."))
        self.assertLess(text.index("వివరణ పాఠం."), text.index("భావ పాఠం"))
        self.assertNotIn("ప్రతిపదార్థ", text)
        self.assertNotIn("గమనిక పాఠం", text)
        self.assertNotIn("not readable", text)
        self.assertNotIn("రెండో అధ్యాయ", text)  # other chapter filtered out

    def test_prose_translation_and_cleaning(self):
        verse = Verse(id="p1", global_index=1, chapter_index=1, number="1",
                      devanagari="Original.", source_text="Original.",
                      translation="**అనువాదం** <b>పాఠం</b>.",
                      source_language="english", kind="paragraph",
                      status="done")
        text = build_chapter_text([verse], source_language="english")
        self.assertEqual(text, "అనువాదం పాఠం .")
        self.assertEqual(
            clean_narration_text("[generation failed, please retry] ok"), "ok")


def hermetic_tts(which_map, say_output=SAY_VOICES_TELUGU, run_side_effect=None):
    """Patch which/subprocess.run and install-dir fallbacks for tts tests."""
    def fake_run(command, **kwargs):
        if run_side_effect is not None:
            return run_side_effect(command, **kwargs)
        return subprocess.CompletedProcess(command, 0, stdout=say_output,
                                           stderr="")
    return (patch.object(audio.shutil, "which",
                         side_effect=lambda name: which_map.get(name)),
            patch.object(audio.subprocess, "run", side_effect=fake_run),
            patch.object(audio, "_PIPER_BIN_DIRS", ()),
            patch.object(audio, "_PIPER_MODEL_DIRS", ()))


class TtsStatusTests(unittest.TestCase):
    def status(self, which_map, say_output=SAY_VOICES_TELUGU, **kwargs):
        patches = hermetic_tts(which_map, say_output)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        kwargs.setdefault("environ", {})
        return tts_status(**kwargs)

    def test_parse_say_voices(self):
        voices = parse_say_voices(SAY_VOICES_TELUGU)
        self.assertEqual([v["locale"] for v in voices],
                         ["en_US", "te_IN", "hi_IN"])
        self.assertEqual(voices[1]["name"], "Grandma (Telugu (India))")

    def test_say_with_telugu_voice_available(self):
        status = self.status({"say": "/usr/bin/say"})
        self.assertTrue(status["available"])
        self.assertEqual(status["engine"], "say")
        self.assertEqual(status["voice"], "Grandma (Telugu (India))")
        self.assertEqual(status["setup_hint"], "")

    def test_say_without_telugu_voice_unavailable(self):
        status = self.status({"say": "/usr/bin/say"},
                             say_output=SAY_VOICES_NO_TELUGU)
        self.assertFalse(status["available"])
        self.assertIsNone(status["engine"])
        self.assertIn("no Telugu voice", status["detail"])
        self.assertIn("TELUGU_BOOK_PIPER_MODEL", status["setup_hint"])

    def test_piper_via_env_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "te_IN-test.onnx"
            model.write_bytes(b"onnx")
            status = self.status(
                {"piper": "/opt/homebrew/bin/piper"},
                say_output=SAY_VOICES_NO_TELUGU,
                environ={"TELUGU_BOOK_PIPER_MODEL": str(model)})
            self.assertTrue(status["available"])
            self.assertEqual(status["engine"], "piper")
            self.assertEqual(status["piper_model"], str(model))

    def test_piper_binary_without_model_unavailable(self):
        status = self.status({"piper": "/usr/local/bin/piper"},
                             say_output=SAY_VOICES_NO_TELUGU)
        self.assertFalse(status["available"])
        self.assertIn("no Telugu .onnx model", status["detail"])

    def test_specific_preference_not_silently_swapped(self):
        status = self.status({"say": "/usr/bin/say"}, engine="piper")
        self.assertFalse(status["available"])
        self.assertIsNone(status["engine"])


class SynthesizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.calls = []

    def fake_engine(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if command[1:3] == ["-v", "?"]:
            return subprocess.CompletedProcess(
                command, 0, stdout=SAY_VOICES_TELUGU, stderr="")
        flag = "-o" if "-o" in command else "--output_file"
        Path(command[command.index(flag) + 1]).write_bytes(b"audio-bytes")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def run_synth(self, which_map, output, **kwargs):
        patches = hermetic_tts(which_map, run_side_effect=self.fake_engine)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        kwargs.setdefault("environ", {})
        return synthesize_chapter("తెలుగు పాఠం.", output, **kwargs)

    def test_say_synthesis_text_via_stdin_no_shell(self):
        out = self.dir / "chapter-1.aiff"
        result = self.run_synth({"say": "/usr/bin/say"}, out)
        self.assertEqual(result, out)
        self.assertEqual(out.read_bytes(), b"audio-bytes")
        command, kwargs = self.calls[-1]
        self.assertEqual(command[:3],
                         ["/usr/bin/say", "-v", "Grandma (Telugu (India))"])
        self.assertEqual(command[-2:], ["-f", "-"])
        self.assertEqual(kwargs["input"], "తెలుగు పాఠం.")
        self.assertNotIn("shell", kwargs)
        self.assertIn("timeout", kwargs)

    def test_say_wav_uses_data_format_and_suffixless_path(self):
        out = self.dir / "chapter-1"
        result = self.run_synth({"say": "/usr/bin/say"}, out)
        self.assertEqual(result, self.dir / "chapter-1.aiff")
        wav = self.dir / "chapter-2.wav"
        self.run_synth({"say": "/usr/bin/say"}, wav)
        self.assertIn("--data-format=LEI16@22050", self.calls[-1][0])

    def test_piper_synthesis(self):
        model = self.dir / "te_IN-test.onnx"
        model.write_bytes(b"onnx")
        out = self.dir / "chapter-1.wav"
        result = self.run_synth(
            {"piper": "/usr/local/bin/piper"}, out, engine="piper",
            environ={"TELUGU_BOOK_PIPER_MODEL": str(model)})
        self.assertEqual(result, out)
        command, kwargs = self.calls[-1]
        self.assertEqual(command[0], "/usr/local/bin/piper")
        self.assertIn("--model", command)
        self.assertEqual(kwargs["input"], "తెలుగు పాఠం.")

    def test_skip_existing_unless_force(self):
        out = self.dir / "chapter-1.aiff"
        out.write_bytes(b"already narrated")
        # No engine patches at all: checkpoint hit must not need TTS.
        self.assertEqual(synthesize_chapter("పాఠం.", out), out)
        self.assertEqual(out.read_bytes(), b"already narrated")
        self.run_synth({"say": "/usr/bin/say"}, out, force=True)
        self.assertEqual(out.read_bytes(), b"audio-bytes")

    def test_mp3_and_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            self.run_synth({"say": "/usr/bin/say"}, self.dir / "x.mp3")
        with self.assertRaises(ValueError):
            synthesize_chapter("  ", self.dir / "x.aiff")

    def test_engine_failure_leaves_no_partial_output(self):
        def failing(command, **kwargs):
            if command[1:3] == ["-v", "?"]:
                return subprocess.CompletedProcess(
                    command, 0, stdout=SAY_VOICES_TELUGU, stderr="")
            Path(command[command.index("-o") + 1]).write_bytes(b"partial")
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="voice exploded")
        patches = hermetic_tts({"say": "/usr/bin/say"},
                               run_side_effect=failing)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        out = self.dir / "chapter-1.aiff"
        with self.assertRaises(TTSError):
            synthesize_chapter("పాఠం.", out, environ={})
        self.assertFalse(out.exists())
        self.assertEqual(list(self.dir.iterdir()), [])  # temp cleaned up

    def test_timeout_raises_tts_error(self):
        def timing_out(command, **kwargs):
            if command[1:3] == ["-v", "?"]:
                return subprocess.CompletedProcess(
                    command, 0, stdout=SAY_VOICES_TELUGU, stderr="")
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))
        patches = hermetic_tts({"say": "/usr/bin/say"},
                               run_side_effect=timing_out)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        with self.assertRaises(TTSError):
            synthesize_chapter("పాఠం.", self.dir / "c.aiff",
                               timeout=5, environ={})

    def test_unavailable_engine_raises_with_hint(self):
        patches = hermetic_tts({}, say_output=SAY_VOICES_NO_TELUGU)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        with self.assertRaises(TTSError) as ctx:
            synthesize_chapter("పాఠం.", self.dir / "c.aiff", environ={})
        self.assertIn("TELUGU_BOOK_PIPER_MODEL", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
