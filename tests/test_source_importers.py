import io
import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.source_importers import (
    SUPPORTED_EXTENSIONS, import_summary, parse_source_import)


def make_zip(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def make_epub():
    container = """<?xml version="1.0"?>
<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
 <rootfiles><rootfile full-path="OEBPS/content.opf"
  media-type="application/oebps-package+xml"/></rootfiles></container>"""
    opf = """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
 <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:title>The River Book</dc:title><dc:creator>A. Writer</dc:creator>
 </metadata>
 <manifest>
  <item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
  <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  <item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>
 </manifest>
 <spine>
  <itemref idref="cover" linear="no"/>
  <itemref idref="c1"/><itemref idref="c2"/>
 </spine></package>"""
    ch1 = """<html xmlns="http://www.w3.org/1999/xhtml"><head>
<title>ignored</title><style>p{color:red}</style></head><body>
<h1>Chapter One</h1><p>The river &amp; the village.</p>
<script>alert("x")</script><p>Second para.</p></body></html>"""
    ch2 = """<html><head><title>Chapter Two</title></head><body>
<p>No heading here.</p><h3>A subsection</h3><p>More text.</p>
</body></html>"""
    return make_zip({"mimetype": "application/epub+zip",
                     "META-INF/container.xml": container,
                     "OEBPS/content.opf": opf,
                     "OEBPS/ch1.xhtml": ch1, "OEBPS/ch2.xhtml": ch2,
                     "OEBPS/cover.xhtml": "<html><body>COVER</body></html>"})


def make_docx():
    core = """<?xml version="1.0"?>
<cp:coreProperties xmlns:cp="x" xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:title>Docx Book</dc:title><dc:creator>D. Author</dc:creator>
</cp:coreProperties>"""
    document = """<?xml version="1.0"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body>
<w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:t>Docx Book</w:t></w:r></w:p>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Chapter 1</w:t></w:r></w:p>
<w:p><w:r><w:t>Hello </w:t></w:r><w:hyperlink><w:r><w:t>world</w:t></w:r></w:hyperlink><w:r><w:tab/><w:t>again.</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>listed</w:t></w:r></w:p>
<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Chapter 2</w:t></w:r></w:p>
<w:p><w:r><w:t>End.</w:t></w:r></w:p>
</w:body></w:document>"""
    return make_zip({"[Content_Types].xml": "<Types/>",
                     "docProps/core.xml": core,
                     "word/document.xml": document})


class SourceImporterTests(unittest.TestCase):
    def test_supported_extensions(self):
        for ext in (".epub", ".docx", ".txt", ".md", ".html"):
            self.assertIn(ext, SUPPORTED_EXTENSIONS)

    def test_epub_spine_metadata_and_stripping(self):
        parsed = parse_source_import("river.epub", make_epub())
        self.assertEqual(parsed["title"], "The River Book")
        self.assertEqual(parsed["author"], "A. Writer")
        self.assertEqual(parsed["source_type"], "epub")
        self.assertEqual([c["title"] for c in parsed["chapters"]],
                         ["Chapter One", "Chapter Two"])
        self.assertEqual(parsed["chapters"][0]["paragraphs"],
                         ["The river & the village.", "Second para."])
        self.assertIn("A subsection", parsed["chapters"][1]["paragraphs"])
        self.assertNotIn("alert", parsed["text"])
        self.assertNotIn("COVER", parsed["text"])

    def test_docx_styles_and_core_properties(self):
        parsed = parse_source_import("book.docx", make_docx())
        self.assertEqual((parsed["title"], parsed["author"]),
                         ("Docx Book", "D. Author"))
        self.assertEqual([c["title"] for c in parsed["chapters"]],
                         ["Chapter 1", "Chapter 2"])
        self.assertEqual(parsed["chapters"][0]["paragraphs"],
                         ["Hello world again.", "• listed"])

    def test_txt_title_author_and_chapters(self):
        data = ("My Story\nby Jane Doe\n\nChapter 1\nIt began.\n"
                "Wrapped line.\n\nChapter 2\nIt ended.\n").encode()
        parsed = parse_source_import("my_story.txt", data)
        self.assertEqual((parsed["title"], parsed["author"]),
                         ("My Story", "Jane Doe"))
        self.assertEqual([c["title"] for c in parsed["chapters"]],
                         ["Chapter 1", "Chapter 2"])
        self.assertEqual(parsed["chapters"][0]["paragraphs"],
                         ["It began. Wrapped line."])

    def test_txt_utf16_and_filename_title(self):
        parsed = parse_source_import(
            "plain-notes.txt", "Just one paragraph.".encode("utf-16"))
        self.assertEqual(parsed["title"], "plain notes")
        self.assertEqual(parsed["chapters"][0]["paragraphs"],
                         ["Just one paragraph."])
        self.assertTrue(any("no chapter headings" in w
                            for w in parsed["warnings"]))

    def test_markdown_frontmatter_headings_lists_links(self):
        data = b"""---
title: Md Book
author: M. Author
---
# Md Book

Intro with **bold** and [a link](https://example.com).

## Chapter One

- first
- second

1. numbered

<script>evil()</script>

### Detail

> quoted words
"""
        parsed = parse_source_import("book.md", data)
        self.assertEqual((parsed["title"], parsed["author"]),
                         ("Md Book", "M. Author"))
        self.assertEqual([c["title"] for c in parsed["chapters"]],
                         ["Introduction", "Chapter One"])
        self.assertEqual(parsed["chapters"][0]["paragraphs"],
                         ["Intro with bold and a link."])
        self.assertEqual(parsed["chapters"][1]["paragraphs"][:3],
                         ["• first", "• second", "1. numbered"])
        self.assertIn("Detail", parsed["chapters"][1]["paragraphs"])
        self.assertIn("quoted words", parsed["chapters"][1]["paragraphs"])
        self.assertNotIn("evil", parsed["text"])

    def test_html_metadata_headings_and_stripping(self):
        data = b"""<html><head><title>Html Book</title>
<meta name="author" content="H. Author"><style>x{}</style></head>
<body><nav>menu junk</nav><h1>Html Book</h1><p>Preface.</p>
<h2>Chapter 1</h2><p>One &amp; two.</p><ul><li>item</li></ul>
<script>evil()</script></body></html>"""
        parsed = parse_source_import("page.htm", data)
        self.assertEqual((parsed["title"], parsed["author"],
                          parsed["source_type"]),
                         ("Html Book", "H. Author", "html"))
        self.assertEqual([c["title"] for c in parsed["chapters"]],
                         ["Introduction", "Chapter 1"])
        self.assertEqual(parsed["chapters"][1]["paragraphs"],
                         ["One & two.", "• item"])
        self.assertNotIn("menu junk", parsed["text"])
        self.assertNotIn("evil", parsed["text"])

    def test_summary(self):
        parsed = parse_source_import("a.txt", b"Chapter 1\nHello world.\n")
        summary = import_summary(parsed)
        self.assertEqual(summary["chapter_count"], 1)
        self.assertEqual(summary["paragraph_count"], 1)
        self.assertEqual(summary["source_type"], "txt")
        self.assertGreater(summary["word_count"], 2)
        with self.assertRaises(ValueError):
            import_summary({"nope": True})

    def test_corrupt_and_unsupported_rejected(self):
        cases = [
            ("book.epub", b"not a zip"),
            ("book.docx", b"not a zip"),
            ("book.epub", make_zip({"x.txt": "hi"})),          # no OPF
            ("book.docx", make_zip({"x.txt": "hi"})),          # no document
            ("book.pdf", b"%PDF-1.4"),
            ("book", b"hello"),
            ("book.txt", b""),
            ("book.txt", b"   \n\n  "),
            ("book.html", b"<html><body><script>x</script></body></html>"),
            ("book.md", b"# Only a heading\n"),
        ]
        for filename, data in cases:
            with self.subTest(filename=filename, data=data[:20]):
                with self.assertRaises(ValueError):
                    parse_source_import(filename, data)

    def test_xml_entity_rejected(self):
        evil = make_zip({"word/document.xml":
                         '<?xml version="1.0"?><!DOCTYPE x '
                         '[<!ENTITY a "boom">]><w:document/>'})
        with self.assertRaises(ValueError):
            parse_source_import("evil.docx", evil)


if __name__ == "__main__":
    unittest.main()
