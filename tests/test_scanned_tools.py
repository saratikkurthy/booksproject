"""Local PDF tools (scanned_tools): compress/split/merge/extract/outline.

Pure helpers are tested unconditionally; synthetic-PDF tests skip
cleanly when PyMuPDF (or Pillow, for image fixtures) is absent.
"""
import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import scanned_tools as tools
from telugu_book.scanned_tools import (
    PyMuPDFUnavailableError,
    ScannedToolsError,
    chapter_ranges,
    every_n_ranges,
    normalize_headings,
    parse_page_ranges,
    parse_page_selection,
    resolve_quality_preset,
    safe_filename,
    safe_stem,
)

try:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
except ImportError:
    fitz = None

try:
    from PIL import Image
except ImportError:
    Image = None


class RangeParsingTests(unittest.TestCase):
    def test_basic_ranges(self):
        self.assertEqual(parse_page_ranges("1-3,5,8-10", 10),
                         [(1, 3), (5, 5), (8, 10)])
        self.assertEqual(parse_page_ranges(" 2 - 4 ; 7 ", 10),
                         [(2, 4), (7, 7)])
        self.assertEqual(parse_page_ranges("1–3", 10), [(1, 3)])  # en-dash
        self.assertEqual(parse_page_ranges(4, 10), [(4, 4)])

    def test_open_ended_ranges(self):
        self.assertEqual(parse_page_ranges("8-", 10), [(8, 10)])
        self.assertEqual(parse_page_ranges("-3", 10), [(1, 3)])
        with self.assertRaises(ValueError):
            parse_page_ranges("8-")  # needs page count

    def test_iterable_forms_preserve_order_and_duplicates(self):
        self.assertEqual(parse_page_ranges([(3, 4), 1, "6-7"], 10),
                         [(3, 4), (1, 1), (6, 7)])
        self.assertEqual(parse_page_selection("3,1-2,3", 10),
                         [3, 1, 2, 3])
        self.assertEqual(
            parse_page_selection("3,1-2,3", 10, dedupe=True), [3, 1, 2])

    def test_invalid_ranges(self):
        for spec in ("", "  ", "0", "3-1", "a-b", "1..3", "1-", []):
            with self.assertRaises(ValueError, msg=repr(spec)):
                # "1-" is only invalid without a page count.
                parse_page_ranges(spec, None if spec == "1-" else 10)
        with self.assertRaises(ValueError):
            parse_page_ranges("9-11", 10)  # beyond the book
        with self.assertRaises(ValueError):
            parse_page_ranges([(1, 2, 3)], 10)
        with self.assertRaises(ValueError):
            parse_page_ranges([True], 10)

    def test_every_n_ranges(self):
        self.assertEqual(every_n_ranges(10, 3),
                         [(1, 3), (4, 6), (7, 9), (10, 10)])
        self.assertEqual(every_n_ranges(5, 5), [(1, 5)])
        self.assertEqual(every_n_ranges(5, 99), [(1, 5)])
        with self.assertRaises(ValueError):
            every_n_ranges(5, 0)


class HeadingAndChapterTests(unittest.TestCase):
    def test_normalize_headings_repairs_hierarchy(self):
        headings = [(2, "  First   chapter ", 1),
                    (4, "Deep section", 2),
                    (1, "Second chapter", 5),
                    {"level": 3, "title": "Sub", "page": 6}]
        self.assertEqual(normalize_headings(headings, 10),
                         [(1, "First chapter", 1),
                          (2, "Deep section", 2),
                          (1, "Second chapter", 5),
                          (2, "Sub", 6)])
        self.assertEqual(normalize_headings([], 10), [])

    def test_normalize_headings_rejects_bad_entries(self):
        for headings in ([(1, "", 1)], [(0, "Title", 1)],
                         [(1, "Title", 0)], [(1, "Title", 11)],
                         [("x", "Title", 1)], [(1, "Title")]):
            with self.assertRaises(ValueError, msg=repr(headings)):
                normalize_headings(headings, 10)

    def test_chapter_ranges_with_front_matter(self):
        outline = [(1, "Chapter One", 3), (2, "Section", 4),
                   (1, "Chapter Two", 7)]
        self.assertEqual(
            chapter_ranges(outline, 10),
            [{"title": "Front matter", "start": 1, "end": 2, "level": 1},
             {"title": "Chapter One", "start": 3, "end": 6, "level": 1},
             {"title": "Chapter Two", "start": 7, "end": 10,
              "level": 1}])
        self.assertEqual(
            chapter_ranges(outline, 10, include_front_matter=False)[0],
            {"title": "Chapter One", "start": 3, "end": 6, "level": 1})
        self.assertEqual(
            chapter_ranges(outline, 10, level=2),
            [{"title": "Front matter", "start": 1, "end": 3, "level": 2},
             {"title": "Section", "start": 4, "end": 10, "level": 2}])

    def test_chapter_ranges_ignores_junk_and_same_page(self):
        outline = [(1, "Bad page", 99), (1, "", 2), (1, "One", 2),
                   (1, "Also page two", 2), ("x", "Broken", 3)]
        self.assertEqual(
            [c["title"] for c in chapter_ranges(outline, 5)],
            ["Front matter", "One"])
        self.assertEqual(chapter_ranges([], 5), [])
        self.assertEqual(chapter_ranges([(2, "Sub only", 1)], 5), [])


class SafeFilenameTests(unittest.TestCase):
    def test_traversal_and_hostile_characters(self):
        self.assertEqual(
            safe_filename("../../etc/passwd", suffix=".pdf"),
            "passwd.pdf")
        self.assertEqual(
            safe_filename(r"C:\books\a:b*c?.pdf", suffix=".pdf"),
            "a_b_c.pdf")
        self.assertEqual(safe_filename("..."), "file")
        self.assertEqual(safe_filename("", default="chapter",
                                       suffix=".pdf"),
                         "chapter.pdf")

    def test_unicode_and_reserved_names(self):
        self.assertEqual(
            safe_filename("మొదటి అధ్యాయం", suffix=".pdf"),
            "మొదటి అధ్యాయం.pdf")
        self.assertEqual(safe_filename("CON.pdf", suffix=".pdf"),
                         "CON_.pdf")
        self.assertEqual(safe_stem("/tmp/My Book (scan).pdf"),
                         "My Book (scan)")

    def test_length_cap_keeps_suffix(self):
        name = safe_filename("x" * 300, suffix=".pdf", max_length=40)
        self.assertEqual(len(name), 40)
        self.assertTrue(name.endswith(".pdf"))


class QualityAndAtomicTests(unittest.TestCase):
    def test_quality_presets_and_aliases(self):
        self.assertEqual(resolve_quality_preset("balanced")[0], "balanced")
        self.assertEqual(resolve_quality_preset(" SMALL ")[0], "smaller")
        self.assertEqual(resolve_quality_preset(None)[0], "balanced")
        self.assertEqual(resolve_quality_preset("best")[1]["dpi"], 300)
        with self.assertRaises(ValueError):
            resolve_quality_preset("tiny")

    def test_atomic_write_replaces_and_leaves_no_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sub" / "out.pdf"
            tools._atomic_write_bytes(target, b"first")
            tools._atomic_write_bytes(target, b"second-longer")
            self.assertEqual(target.read_bytes(), b"second-longer")
            self.assertEqual([p.name for p in target.parent.iterdir()],
                             ["out.pdf"])

    def test_atomic_write_failure_keeps_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.pdf"
            target.write_bytes(b"original")
            with mock.patch.object(tools.os, "replace",
                                   side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    tools._atomic_write_bytes(target, b"new")
            self.assertEqual(target.read_bytes(), b"original")
            self.assertEqual([p.name for p in Path(tmp).iterdir()],
                             ["out.pdf"])  # temp cleaned up

    def test_missing_pymupdf_error_is_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "book.pdf"
            source.write_bytes(b"%PDF-fake")
            with mock.patch.dict(sys.modules,
                                 {"pymupdf": None, "fitz": None}):
                self.assertFalse(tools.pymupdf_available())
                with self.assertRaises(PyMuPDFUnavailableError) as ctx:
                    tools.read_outline(source)
            self.assertIn("PyMuPDF", str(ctx.exception))
            self.assertIn("pip install PyMuPDF", str(ctx.exception))

    def test_validation_before_pymupdf(self):
        # Argument errors surface even without PyMuPDF installed.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "book.pdf"
            source.write_bytes(b"%PDF-fake")
            with self.assertRaises(ValueError):
                tools.compress_pdf(source, Path(tmp) / "o.pdf",
                                   quality="bogus")
            with self.assertRaises(ValueError):
                tools.compress_pdf(source, source)  # same in/out
            with self.assertRaises(ValueError):
                tools.split_pdf(source, tmp)  # no mode chosen
            with self.assertRaises(ValueError):
                tools.split_pdf(source, tmp, ranges="1-2", every_n=2)
            with self.assertRaises(ValueError):
                tools.merge_pdfs([source], Path(tmp) / "o.pdf")
            with self.assertRaises(FileNotFoundError):
                tools.read_outline(Path(tmp) / "missing.pdf")


def make_pdf(path, pages=6, outline=None, title="Synthetic Book",
             image_pages=()):
    """Synthetic text PDF; image_pages get a large noisy PNG each."""
    doc = fitz.open()
    for page_no in range(1, pages + 1):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), f"Page {page_no} text")
        if page_no in image_pages:
            noise = Image.frombytes(
                "RGB", (900, 1200),
                os.urandom(900 * 1200 * 3))
            buffer = io.BytesIO()
            noise.save(buffer, format="PNG")
            page.insert_image(fitz.Rect(36, 100, 576, 700),
                              stream=buffer.getvalue())
    doc.set_metadata({"title": title, "author": "Tester"})
    if outline:
        doc.set_toc([list(entry) for entry in outline])
    doc.save(path)
    doc.close()
    return Path(path)


def page_texts(path):
    with fitz.open(path) as doc:
        return [page.get_text() for page in doc]


@unittest.skipIf(fitz is None, "PyMuPDF not installed")
class PdfToolTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.book = make_pdf(
            self.root / "book.pdf", pages=6,
            outline=[(1, "Chapter One", 2), (2, "Section A", 3),
                     (1, "Chapter Two", 5)])

    def tearDown(self):
        self._tmp.cleanup()

    def test_read_and_add_outline_round_trip(self):
        self.assertEqual(
            tools.read_outline(self.book),
            [(1, "Chapter One", 2), (2, "Section A", 3),
             (1, "Chapter Two", 5)])
        out = self.root / "outlined.pdf"
        result = tools.add_outline(
            self.book, out,
            [(1, "Part One", 1), (3, "Nested", 4), (1, "Part Two", 6)])
        self.assertEqual(result["count"], 3)
        self.assertEqual(tools.read_outline(out),
                         [(1, "Part One", 1), (2, "Nested", 4),
                          (1, "Part Two", 6)])
        appended = self.root / "appended.pdf"
        tools.add_outline(out, appended, [(1, "Appendix", 6)],
                          replace=False)
        self.assertEqual(tools.read_outline(appended)[-1],
                         (1, "Appendix", 6))
        cleared = self.root / "cleared.pdf"
        tools.add_outline(out, cleared, [])
        self.assertEqual(tools.read_outline(cleared), [])
        with self.assertRaises(ValueError):
            tools.add_outline(self.book, self.root / "bad.pdf",
                              [(1, "Nowhere", 99)])
        self.assertFalse((self.root / "bad.pdf").exists())

    def test_pdf_info(self):
        info = tools.pdf_info(self.book)
        self.assertEqual(info["pages"], 6)
        self.assertEqual(info["outline_count"], 3)
        self.assertEqual(info["metadata"]["title"], "Synthetic Book")
        self.assertGreater(info["bytes"], 0)

    def test_split_by_ranges_every_n_and_chapters(self):
        result = tools.split_pdf(self.book, self.root / "ranges",
                                 ranges="1-2,4,5-6")
        self.assertEqual(result["mode"], "ranges")
        self.assertEqual([o["pages"] for o in result["outputs"]],
                         [2, 1, 2])
        self.assertIn("Page 4 text",
                      page_texts(result["outputs"][1]["path"])[0])
        # Outline entries inside a part are remapped to part pages.
        self.assertEqual(
            tools.read_outline(result["outputs"][2]["path"]),
            [(1, "Chapter Two", 1)])

        result = tools.split_pdf(self.book, self.root / "every",
                                 every_n=4)
        self.assertEqual([(o["start"], o["end"])
                          for o in result["outputs"]],
                         [(1, 4), (5, 6)])

        result = tools.split_pdf(self.book, self.root / "chapters",
                                 by_chapters=True)
        self.assertEqual([o["title"] for o in result["outputs"]],
                         ["Front matter", "Chapter One", "Chapter Two"])
        self.assertEqual([(o["start"], o["end"])
                          for o in result["outputs"]],
                         [(1, 1), (2, 4), (5, 6)])
        self.assertIn("Chapter One", result["outputs"][1]["path"].name)
        self.assertEqual(
            tools.read_outline(result["outputs"][1]["path"]),
            [(1, "Chapter One", 1), (2, "Section A", 2)])

    def test_split_chapters_without_outline_errors(self):
        plain = make_pdf(self.root / "plain.pdf", pages=2)
        with self.assertRaises(ScannedToolsError):
            tools.split_pdf(plain, self.root / "out", by_chapters=True)
        self.assertFalse((self.root / "out").exists())

    def test_split_never_overwrites_source_in_same_dir(self):
        result = tools.split_pdf(self.book, self.root, ranges="1-6",
                                 name_template="{stem}")
        self.assertNotEqual(result["outputs"][0]["path"], self.book)
        self.assertEqual(len(page_texts(self.book)), 6)

    def test_merge_preserves_order_and_outline(self):
        other = make_pdf(self.root / "other.pdf", pages=2,
                         outline=[(1, "Other Chapter", 1)],
                         title="Other")
        out = self.root / "merged.pdf"
        result = tools.merge_pdfs([self.book, other], out)
        self.assertEqual(result["pages"], 8)
        self.assertEqual(result["input_pages"], [6, 2])
        texts = page_texts(out)
        self.assertIn("Page 6 text", texts[5])
        self.assertIn("Page 1 text", texts[6])
        self.assertEqual(tools.read_outline(out)[-1],
                         (1, "Other Chapter", 7))

        bookmarked = self.root / "merged-bookmarks.pdf"
        tools.merge_pdfs([self.book, other], bookmarked,
                         add_file_bookmarks=True)
        outline = tools.read_outline(bookmarked)
        self.assertEqual(outline[0], (1, "book", 1))
        self.assertIn((2, "Chapter One", 2), outline)
        self.assertIn((1, "other", 7), outline)

    def test_extract_pages_reorders_and_remaps_outline(self):
        out = self.root / "extract.pdf"
        result = tools.extract_pages(self.book, out, "5,2-3")
        self.assertEqual(result["pages"], [5, 2, 3])
        texts = page_texts(out)
        self.assertIn("Page 5 text", texts[0])
        self.assertIn("Page 2 text", texts[1])
        self.assertEqual(tools.read_outline(out),
                         [(1, "Chapter Two", 1),
                          (1, "Chapter One", 2),
                          (2, "Section A", 3)])

    def test_overwrite_guard_and_corrupt_pdf(self):
        out = self.root / "extract.pdf"
        tools.extract_pages(self.book, out, "1")
        with self.assertRaises(FileExistsError):
            tools.extract_pages(self.book, out, "1", overwrite=False)
        corrupt = self.root / "corrupt.pdf"
        corrupt.write_bytes(b"this is not a pdf at all")
        target = self.root / "never.pdf"
        with self.assertRaises(ScannedToolsError):
            tools.extract_pages(corrupt, target, "1")
        self.assertFalse(target.exists())


@unittest.skipIf(fitz is None or Image is None,
                 "PyMuPDF/Pillow not installed")
class ImageToolTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.scanned = make_pdf(
            self.root / "scanned.pdf", pages=3,
            outline=[(1, "Chapter One", 1)], image_pages=(1, 2, 3))

    def tearDown(self):
        self._tmp.cleanup()

    def test_compress_reencodes_images_and_keeps_text_outline(self):
        out = self.root / "compressed.pdf"
        result = tools.compress_pdf(self.scanned, out,
                                    quality="balanced")
        self.assertTrue(result["smaller_than_source"], result)
        self.assertTrue(result["meets_target"])
        self.assertEqual(result["pages"], 3)
        self.assertGreaterEqual(result["images_reencoded"], 1)
        self.assertLess(result["output_bytes"], result["source_bytes"])
        texts = page_texts(out)
        self.assertIn("Page 1 text", texts[0])  # text layer preserved
        self.assertEqual(tools.read_outline(out),
                         [(1, "Chapter One", 1)])
        with fitz.open(out) as doc:
            self.assertEqual(doc.metadata["title"], "Synthetic Book")

    def test_compress_explicit_target_and_presets(self):
        source_bytes = self.scanned.stat().st_size
        out = self.root / "tiny.pdf"
        result = tools.compress_pdf(
            self.scanned, out, quality="best",
            target_bytes=source_bytes // 4)
        self.assertEqual(result["quality"], "best")
        self.assertTrue(result["meets_target"], result)
        self.assertLessEqual(result["output_bytes"],
                             source_bytes // 4)
        smaller = tools.compress_pdf(self.scanned,
                                     self.root / "smaller.pdf",
                                     quality="smaller")
        self.assertTrue(smaller["smaller_than_source"])

    def test_extract_images_zip(self):
        out = self.root / "images.zip"
        result = tools.extract_images_zip(self.scanned, out)
        self.assertEqual(result["count"], 3)
        self.assertEqual([img["page"] for img in result["images"]],
                         [1, 2, 3])
        with zipfile.ZipFile(out) as archive:
            names = archive.namelist()
            self.assertEqual(names,
                             [img["name"] for img in result["images"]])
            for name in names:
                self.assertGreater(len(archive.read(name)), 0)
        one_page = tools.extract_images_zip(
            self.scanned, self.root / "one.zip", pages="2")
        self.assertEqual(one_page["count"], 1)
        self.assertEqual(one_page["images"][0]["page"], 2)

    def test_extract_images_zip_no_images_writes_nothing(self):
        plain = make_pdf(self.root / "plain.pdf", pages=2)
        out = self.root / "empty.zip"
        with self.assertRaises(ScannedToolsError):
            tools.extract_images_zip(plain, out)
        self.assertFalse(out.exists())
        with self.assertRaises(ScannedToolsError):
            tools.extract_images_zip(self.scanned, out,
                                     min_width=100000)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
