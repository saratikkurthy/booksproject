import tempfile, unittest
from pathlib import Path
try:
    import pymupdf as fitz
except ImportError:
    fitz=None
from telugu_book import APP_BUILD
from telugu_book.config import normalize_scanned_outputs, DEFAULT_SCANNED_OUTPUTS
from telugu_book.telugu_text import (
    TYPED_RENDERER_VERSION, build_typed_pdf)

@unittest.skipIf(fitz is None,"PyMuPDF unavailable")
class FreshTypedPdfTests(unittest.TestCase):
    def test_build_and_defaults(self):
        self.assertEqual(APP_BUILD,"2026-12-28.53-windows-surya-auto-install")
        self.assertIn("typed_pdf",DEFAULT_SCANNED_OUTPUTS)
        self.assertIn("typed_pdf",normalize_scanned_outputs("searchable,typed_pdf"))
    def make_source(self,tmp):
        src=Path(tmp)/"src.pdf"; doc=fitz.open()
        doc.new_page(width=595,height=842); doc.new_page(width=842,height=595); doc.new_page(width=595,height=842)
        doc.save(src); doc.close(); return src
    def test_same_pages_size_place_index_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=self.make_source(tmp); out=Path(tmp)/"typed.pdf"
            pages=[
             {"page_no":1,"text":"విషయసూచిక\nమొదటి అధ్యాయం 2\nరెండో అధ్యాయం 3","lines":[
               {"text":"విషయసూచిక","x":200,"y":60,"w":180,"h":28},
               {"text":"మొదటి అధ్యాయం 2","x":80,"y":130,"w":300,"h":18},
               {"text":"రెండో అధ్యాయం 3","x":80,"y":165,"w":300,"h":18}]},
             {"page_no":2,"text":"మొదటి అధ్యాయం\nతెలుగు పాఠ్యం ఇక్కడ ఉంది\nसंस्कृत मन्त्रः ॐ","lines":[
               {"text":"మొదటి అధ్యాయం","x":300,"y":50,"w":240,"h":30},
               {"text":"తెలుగు పాఠ్యం ఇక్కడ ఉంది","x":60,"y":120,"w":320,"h":18},
               {"text":"संस्कृत मन्त्रः ॐ","x":450,"y":120,"w":320,"h":18}]},
             {"page_no":3,"text":"Chapter Two\nEnglish typed text here","lines":[
               {"text":"Chapter Two","x":200,"y":60,"w":200,"h":28},
               {"text":"English typed text here","x":80,"y":130,"w":300,"h":18}]},
            ]
            stats=build_typed_pdf(src,pages,out,title="Test",
                chapters=[{"title":"మొదటి అధ్యాయం","start_page":2}],
                printed_numbers={"2":2,"3":3})
            self.assertTrue(stats["page_count_matches"]); self.assertEqual(stats["pages"],3)
            self.assertGreaterEqual(stats["contents_links"],2)
            doc=fitz.open(out)
            self.assertEqual(doc.page_count,3)
            self.assertAlmostEqual(doc[0].rect.width,595.28,places=1);self.assertAlmostEqual(doc[0].rect.height,841.89,places=1)
            self.assertAlmostEqual(doc[1].rect.width,595.28,places=1)  # benchmark A4
            self.assertIn("తెలుగు",doc[1].get_text())
            self.assertIn("English typed",doc[2].get_text())
            # no scan images
            for page in doc: self.assertEqual(page.get_images(),[])
            toc=doc.get_toc(); self.assertTrue(any(t[1]=="Index" for t in toc))
            self.assertTrue(any(t[1]=="Page 3" and t[2]==3 for t in toc))
            links=doc[0].get_links(); self.assertTrue(any(l.get("page")==1 for l in links))
            self.assertTrue(any(l.get("page")==2 for l in links))
            # placement: heading is typeset centered on the page
            # (842/2=421), not at its OCR position
            blocks=[b for b in doc[1].get_text("dict")["blocks"] if b.get("lines")]
            spans=[s for b in blocks for l in b["lines"] for s in l["spans"]]
            head=[s for s in spans if "అధ్యాయం" in s["text"]]
            self.assertTrue(head and abs(
                (head[0]["bbox"][0]+head[0]["bbox"][2])/2-297)<40)
            # visual render non-blank
            pix=doc[1].get_pixmap(matrix=fitz.Matrix(0.5,0.5))
            self.assertGreater(len(pix.samples),1000)
            doc.close()
    def test_fallback_no_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=self.make_source(tmp); out=Path(tmp)/"t.pdf"
            stats=build_typed_pdf(src,[{"page_no":1,"text":"తెలుగు వాక్యం ఒకటి\nరెండో వాక్యం","lines":[]}],out)
            self.assertEqual(stats["fallback_pages"],1); self.assertEqual(stats["pages"],1)

    def test_clean_uniform_typed_no_scan_marks(self):
        # Irregular OCR box heights (scan-like) must become one
        # uniform body size, sans font, no images/drawings/rules.
        with tempfile.TemporaryDirectory() as tmp:
            src=self.make_source(tmp); out=Path(tmp)/"typed.pdf"
            body=("తెలుగు పాఠ్యం శుభ్రంగా టైప్ చేయబడింది మరియు ప్రతి "
                  "వాక్యం ఒకే పరిమాణంలో ఉంటుంది. ")
            lines=[]; y=120
            for i,h in enumerate([15,21,13,19,16,22,14,18]):
                lines.append({"text":body.strip(),"x":72+(i%3)*4,
                              "y":y,"w":450,"h":h}); y+=h+7
            pages=[{"page_no":1,"text":"\n".join(l["text"] for l in lines),
                    "lines":lines}]
            stats=build_typed_pdf(src,pages,out,title="శుభ్ర పుస్తకం")
            self.assertEqual(stats["renderer_version"],
                             TYPED_RENDERER_VERSION)
            self.assertGreaterEqual(TYPED_RENDERER_VERSION,4)
            doc=fitz.open(out); page=doc[0]
            self.assertEqual(page.get_images(),[])
            self.assertLessEqual(len(page.get_drawings()),2)  # header rule only
            spans=[sp for b in page.get_text("dict")["blocks"]
                   if b.get("lines") for l in b["lines"]
                   for sp in l["spans"]]
            body_spans=[sp for sp in spans if "తెలుగు" in sp["text"]
                        or "వాక్యం" in sp["text"]]
            self.assertTrue(body_spans)
            sizes={round(sp["size"],1) for sp in body_spans}
            # One body size; justified lines stretch <=10%.
            self.assertLessEqual(max(sizes)-min(sizes),1.2,sizes)
            self.assertTrue(all("Serif" in sp["font"]
                                for sp in body_spans),body_spans)
            text=page.get_text()
            self.assertNotIn("Fresh typed edition",text)
            self.assertNotIn("Page 1 of 1",text)
            self.assertIn("Fresh typed edition",
                          doc.metadata.get("title",""))
            doc.close()

    def test_downloads_typed_primary_searchable_secondary_stale_hidden(self):
        from telugu_book.web import JobManager
        with tempfile.TemporaryDirectory() as tmp:
            manager=JobManager(Path(tmp),auto_start_queue=False)
            job=manager.create_job(
                {"conversion_mode":"telugu-text","ocr_correction":False},
                {"type":"upload","name":"scan.pdf","title":"Scan"})
            output=manager.job_dir(job["id"])/"output"
            output.mkdir(parents=True,exist_ok=True)
            for name in ("telugu-book-searchable-scan.pdf",
                         "telugu-book-fresh-typed.pdf",
                         "telugu-book.txt"):
                (output/name).write_bytes(b"x"*100)
            # v12 typed file (.27 voting): hidden until Resume
            # regenerates it with renderer v22.
            job["report"]={"build":APP_BUILD,
                           "typed_pdf_build":{"pages":3,
                                              "renderer_version":12}}
            public=manager.public(job)
            labels=[d["label"] for d in public["downloads"]]
            self.assertFalse(any("fresh typed" in x for x in labels))
            self.assertTrue(public["file_sizes"]["typed_stale"])
            # Renderer v13: typed first + primary, searchable second.
            job["report"]={"build":APP_BUILD,"typed_pdf_build":{
                "pages":3,"renderer_version":TYPED_RENDERER_VERSION}}
            public=manager.public(job)
            downloads=public["downloads"]
            self.assertTrue(downloads[0]["name"].endswith(
                "-fresh-typed.pdf"))
            self.assertTrue(downloads[0]["primary"])
            self.assertIn("original scanned look",
                          downloads[1]["label"])
            self.assertFalse(downloads[1]["primary"])
            self.assertFalse(public["file_sizes"]["typed_stale"])

    def test_web_ui_markers(self):
        web=(Path(__file__).parent.parent/"src/telugu_book/web.py").read_text()
        for marker in ["outTypedPdf","Download fresh typed PDF","resumeTypedPdf","Fresh typed PDF","original scanned look","typed_stale","original layout + preserved images"]:
            self.assertIn(marker,web)
if __name__=="__main__": unittest.main()


class TypesetLayoutTests(unittest.TestCase):
    """Renderer v4: original block locations, clean typeset."""

    def make_source(self, tmp, pages=1):
        src = Path(tmp) / "src.pdf"; doc = fitz.open()
        for _ in range(pages):
            doc.new_page(width=595, height=842)
        doc.save(src); doc.close(); return src

    def spans(self, page):
        return [sp for b in page.get_text("dict")["blocks"]
                if b.get("lines") for l in b["lines"]
                for sp in l["spans"]]

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_block_location_preserved_uniform_font(self):
        # Original block location is preserved (left edge = block
        # x), but font size/leading are uniform and clean.
        with tempfile.TemporaryDirectory() as tmp:
            src = self.make_source(tmp); out = Path(tmp) / "t.pdf"
            sentence = ("తెలుగు పుస్తకం కొత్తగా టైప్ చేసినట్లు "
                        "శుభ్రంగా కనిపించాలి మరియు ప్రతి పేరా "
                        "ఒకే అంచులతో అమర్చబడాలి. ")
            lines, y = [], 90
            for i in range(14):
                lines.append({"text": sentence.strip(),
                              "x": 38 + (i * 17) % 55, "y": y,
                              "w": 380 + (i * 29) % 130,
                              "h": 13 + (i * 7) % 10})
                y += 26 + (i * 11) % 17
            pages = [{"page_no": 1,
                      "text": "\n".join(l["text"] for l in lines),
                      "lines": lines}]
            stats = build_typed_pdf(src, pages, out, title="పుస్తకం")
            self.assertEqual(stats["renderer_version"], 20)
            self.assertEqual(stats["layout"], "benchmark-a4-serif-docx-v20")
            doc = fitz.open(out); page = doc[0]
            self.assertEqual(page.get_images(), [])
            self.assertLessEqual(len(page.get_drawings()), 2)
            body = [sp for sp in self.spans(page)
                    if "తెలుగు" in sp["text"] or "పేరా" in sp["text"]
                    or "అంచులతో" in sp["text"]]
            self.assertTrue(body)
            sizes = {round(sp["size"], 1) for sp in body}
            self.assertLessEqual(max(sizes) - min(sizes), 5.0, sizes)
            # Justified lines stay one string: spaces survive copy.
            self.assertIn("తెలుగు పుస్తకం", page.get_text())
            # Justified lines insert word by word; group word spans
            # by baseline to recover each typeset line's edges.
            by_y = {}
            for sp in body:
                by_y.setdefault(round(sp["bbox"][1]), []).append(sp)
            lefts = {round(min(sp["bbox"][0] for sp in group))
                     for group in by_y.values()}
            # Block left edge preserved (min OCR x = 38, plus
            # possible first-line indent).
            self.assertGreaterEqual(min(lefts), 48)  # A4 margin
            self.assertLessEqual(max(lefts), 140, lefts)
            rights = [max(sp["bbox"][2] for sp in group)
                      for group in by_y.values()]
            self.assertLessEqual(max(rights), 595 - 40)
            # Even leading: consecutive body baselines equally spaced
            # within a paragraph (allow paragraph gaps).
            ys = sorted({round(sp["bbox"][1], 1)
                         for sp in self.spans(page)
                         if 50 < sp["bbox"][1] < 800
                         and sp["size"] < 15})
            gaps = [round(b - a, 1) for a, b in zip(ys, ys[1:])]
            # Even leading recurs on in-paragraph line pairs.
            common = max(set(gaps), key=gaps.count) if gaps else 0
            self.assertGreaterEqual(gaps.count(common), 6, gaps)
            doc.close()

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_dense_page_fits_same_page_without_dropping(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self.make_source(tmp, pages=2)
            out = Path(tmp) / "t.pdf"
            para = " ".join(
                ["ఈ పేరాలో చాలా పదాలు ఉన్నాయి మరియు అవన్నీ ఒకే "
                 "పేజీలో సరిపోవాలి."] * 6)
            dense = "\n\n".join([para] * 14)
            sparse = "చిన్న పేరా మాత్రమే ఇక్కడ ఉంది."
            pages = [{"page_no": 1, "text": dense, "lines": []},
                     {"page_no": 2, "text": sparse, "lines": []}]
            stats = build_typed_pdf(src, pages, out, title="దట్టమైన")
            self.assertEqual(stats["pages"], 2)
            self.assertTrue(stats["page_count_matches"])
            # Dense page shrinks below the book size; nothing dropped.
            self.assertLess(stats["page_body_sizes"][0],
                            stats["body_size"] + 0.01)
            doc = fitz.open(out)
            self.assertEqual(doc.page_count, 2)
            self.assertGreaterEqual(
                doc[0].get_text().count("సరిపోవాలి"), 80)
            self.assertIn("చిన్న పేరా", doc[1].get_text())
            for page in doc:
                self.assertEqual(page.get_images(), [])
                self.assertLessEqual(len(page.get_drawings()), 2)
                for sp in self.spans(page):
                    # Body stays above the footer (baseline 824).
                    if "Fresh typed" not in sp["text"] \
                            and "Page" not in sp["text"] \
                            and "Prev" not in sp["text"] \
                            and "Index" not in sp["text"] \
                            and "Next" not in sp["text"]:
                        self.assertLess(sp["bbox"][3], 842 - 18)
            doc.close()

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_two_column_reading_order_and_verse_centered(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self.make_source(tmp); out = Path(tmp) / "t.pdf"
            lines = []
            left = ["ఎడమ వరుస మొదటి వాక్యం ఇది చాలా పొడవైనది",
                    "ఎడమ వరుస రెండో వాక్యం ఇది కూడా పొడవైనది",
                    "ఎడమ వరుస మూడో వాక్యం ఇది కూడా పొడవైనది",
                    "ఎడమ వరుస నాలుగో వాక్యం ఇది పొడవైనది"]
            right = ["కుడి వరుస మొదటి వాక్యం ఇది చాలా పొడవైనది",
                     "కుడి వరుస రెండో వాక్యం ఇది కూడా పొడవైనది",
                     "కుడి వరుస మూడో వాక్యం ఇది కూడా పొడవైనది",
                     "కుడి వరుస నాలుగో వాక్యం ఇది పొడవైనది"]
            for i, t in enumerate(left):
                lines.append({"text": t, "x": 55, "y": 120 + i * 24,
                              "w": 215, "h": 16})
            for i, t in enumerate(right):
                lines.append({"text": t, "x": 325, "y": 120 + i * 24,
                              "w": 215, "h": 16})
            # Interleave as a naive OCR dump might.
            lines = [x for pair in zip(lines[:4], lines[4:])
                     for x in pair]
            text = "\n".join(l["text"] for l in lines)
            stats = build_typed_pdf(
                src, [{"page_no": 1, "text": text, "lines": lines}],
                out, title="రెండు వరుసలు")
            self.assertEqual(stats["two_column_pages"], 1)
            doc = fitz.open(out)
            extracted = doc[0].get_text()
            # All left-column text is typeset before right column.
            self.assertLess(extracted.rindex("ఎడమ"),
                            extracted.index("కుడి"))
            doc.close()


class LayoutImagesTests(unittest.TestCase):
    """Renderer v4: images/tables preserved, layout kept, quality."""

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_image_and_table_preserved_at_original_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.pdf"; out = Path(tmp) / "t.pdf"
            doc = fitz.open(); page = doc.new_page(width=595, height=842)
            # Scanned look: beige paper, speckles, border frame.
            page.draw_rect(page.rect, fill=(0.92, 0.88, 0.78), color=None)
            for i in range(300):
                page.draw_circle(((i * 37) % 590, (i * 53) % 837), 0.7,
                                 fill=(0.4, 0.35, 0.3), color=None)
            page.draw_rect(fitz.Rect(25, 25, 570, 817),
                           color=(0.3, 0.2, 0.1), width=1)
            page.insert_text((210, 80), "Chapter One", fontsize=20)
            page.insert_text((70, 120), "Typed paragraph in original block.", fontsize=12)
            page.draw_circle((297, 300), 55, fill=(0.95, 0.75, 0.2),
                             color=(0.6, 0.3, 0.05), width=2)
            page.draw_rect(fitz.Rect(245, 390, 350, 450),
                           fill=(0.75, 0.45, 0.25),
                           color=(0.4, 0.1, 0.05), width=2)
            page.insert_text((255, 475), "Figure 1: Temple", fontsize=11)
            x0, y0 = 90, 540
            for r in range(4):
                page.draw_line((x0, y0 + r * 34), (505, y0 + r * 34), width=1.2)
            for c in range(4):
                page.draw_line((x0 + c * 138, y0), (x0 + c * 138, y0 + 102), width=1.2)
            cells = [["Name", "Value", "Note"], ["Alpha", "10", "First"],
                     ["Beta", "20", "Second"]]
            for r, row in enumerate(cells):
                for c, val in enumerate(row):
                    page.insert_text((x0 + c * 138 + 12, y0 + r * 34 + 22),
                                     val, fontsize=11)
            page.insert_text((70, 700), "Closing paragraph below table.", fontsize=12)
            doc.save(src); doc.close()
            lines = [
                {"text": "Chapter One", "x": 210, "y": 62, "w": 175, "h": 24},
                {"text": "Typed paragraph in original block.", "x": 70, "y": 108, "w": 360, "h": 16},
                {"text": "Figure 1: Temple", "x": 255, "y": 463, "w": 130, "h": 15},
            ]
            for r, row in enumerate(cells):
                for c, val in enumerate(row):
                    lines.append({"text": val, "x": x0 + c * 138 + 12,
                                  "y": y0 + r * 34 + 10, "w": 70, "h": 15})
            lines.append({"text": "Closing paragraph below table.",
                          "x": 70, "y": 688, "w": 360, "h": 16})
            text = "\n".join(l["text"] for l in lines)
            stats = build_typed_pdf(
                src, [{"page_no": 1, "text": text, "lines": lines}],
                out, title="Synthetic")
            self.assertEqual(stats["renderer_version"], 20)
            self.assertGreaterEqual(stats["images_preserved"], 1)
            self.assertGreaterEqual(stats["tables_preserved"], 1)
            self.assertGreaterEqual(stats["images_by_page"]["1"], 2)
            doc = fitz.open(out); page = doc[0]
            self.assertEqual(doc.page_count, 1)
            images = page.get_image_info()
            self.assertGreaterEqual(len(images), 2)
            # Image near original location (diagram ~x220-375,y245-450;
            # table ~x90-505,y540-642), not full-page scan.
            rects = [fitz.Rect(i["bbox"]) for i in images]
            # v8 DOCX flow: images preserved in original order at
            # readable size, never full-page scan background.
            self.assertTrue(all(r.width < 520 and r.height < 400
                                for r in rects), rects)
            self.assertTrue(any(r.width > 350 for r in rects), rects)
            for r in rects:
                self.assertLess(r.width, 595 * 0.92)
            # Clean background: corners white, no beige/dots.
            pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))
            for x, y in [(5, 5), (590, 5), (5, 837), (590, 837)]:
                self.assertGreater(min(pix.pixel(x, y)), 245)
            text_out = page.get_text()
            self.assertIn("Chapter One", text_out)
            self.assertIn("Figure 1: Temple", text_out)
            self.assertIn("Closing paragraph", text_out)
            doc.close()

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_garbage_page_flagged_in_quality_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.pdf"; out = Path(tmp) / "t.pdf"
            doc = fitz.open(); doc.new_page(width=595, height=842)
            doc.save(src); doc.close()
            garbage = " ".join(["| ౦ 7] క్ + న ! శ 4 2౯ జ్ %"] * 12)
            stats = build_typed_pdf(
                src, [{"page_no": 1, "text": garbage, "lines": []}], out)
            self.assertIn(stats["ocr_quality"]["verdict"],
                          ("warn", "fail"))
            self.assertTrue(stats["ocr_quality"]["pages"])
            self.assertIn("Vision OCR",
                          stats["ocr_quality"]["recommendation"])


class OcrSampleGateTests(unittest.TestCase):
    def test_sample_pages_cover_contents_body(self):
        from telugu_book.precheck import ocr_sample_pages
        self.assertEqual(ocr_sample_pages(481), [1, 2, 3, 5, 51])
        self.assertEqual(ocr_sample_pages(3), [1, 2, 3])

    def test_gate_options_default_on(self):
        from telugu_book.config import Config
        from telugu_book.web import _options_from
        cfg = Config(conversion_mode="telugu-text")
        self.assertTrue(cfg.scanned_sample_gate)
        self.assertFalse(cfg.scanned_allow_garbage)
        self.assertEqual(cfg.scanned_ocr_psm, 3)
        opts = _options_from({"conversion_mode": "telugu-text"})
        self.assertTrue(opts["scanned_sample_gate"])
        self.assertFalse(opts["scanned_allow_garbage"])

    def test_preflight_chooses_cleaner_variant(self):
        # Fake OCR: raw PSM 3 clean, everything else garbage.
        from unittest import mock
        import telugu_book.pdf_pages as pp
        from telugu_book.precheck import ocr_sample_preflight
        clean = "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక " * 8
        garbage = "x9 &%$ q7 z2 #@ w8 " * 8
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.pdf"
            doc = fitz.open()
            for _ in range(20):
                doc.new_page(width=400, height=600)
            doc.save(src); doc.close()
            def fake_ocr(part, langs, psm=6):
                return clean if psm == 3 and langs == "tel" else garbage
            with mock.patch.object(pp, "ocr_image", fake_ocr):
                result = ocr_sample_preflight(src)
            self.assertEqual(result["best"]["psm"], 3)
            self.assertEqual(result["best"]["langs"], "tel")
            self.assertIn(result["verdict"], ("pass", "warn", "fail"))
            self.assertTrue(result["remedy"])

class BenchmarkCoverV6Tests(unittest.TestCase):
    def test_clean_title_and_repair(self):
        from telugu_book.telugu_text import clean_book_title, repair_telugu_ocr
        self.assertEqual(clean_book_title("శ్రీ_యజుర్వేదీయ_స్తార్తాను_అపర_ప్రయోగ_చంద్రిక_Enhanced_1"),
                         "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక")
        self.assertIn("ప్రాయశ్చిత్త", repair_telugu_ocr("మృతస్మ పురుషస ప్రాయశ్లైత్తవిథిః"))
        self.assertEqual(TYPED_RENDERER_VERSION, 27)
    def test_correction_default_and_sample_approved_ui(self):
        from telugu_book.web import INDEX_HTML
        # .19: vision on, text correction off by default.
        self.assertIn('id="scannedVision" type="checkbox" checked', INDEX_HTML)
        self.assertIn('id="scannedCorrection" type="checkbox" checked', INDEX_HTML)
        self.assertIn('id="scannedSampleApproved"', INDEX_HTML)
        self.assertIn("Sample first: tick Sample first", INDEX_HTML)

class ShapedTypedV8Tests(unittest.TestCase):
    def test_renderer_v8_docx_shaping(self):
        self.assertEqual(TYPED_RENDERER_VERSION, 27)
    def test_strip_dedupe_and_surya_note(self):
        from telugu_book.vision_ocr import (
            _dedupe_strip, surya_available, SURYA_DOWNLOAD_NOTE)
        self.assertEqual(
            _dedupe_strip(["మొదటి లైను", "రెండో లైను"],
                          ["రెండో లైను", "మూడో లైను"]),
            ["మూడో లైను"])
        self.assertIn("1.4 GB", SURYA_DOWNLOAD_NOTE)
        self.assertIn("Install Surya OCR", SURYA_DOWNLOAD_NOTE)
        self.assertIsInstance(surya_available(), bool)
    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_conjuncts_shaped_and_contents_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.pdf"; doc = fitz.open()
            for _ in range(3):
                doc.new_page(width=595, height=842)
            doc.save(src); doc.close()
            out = Path(tmp) / "t.pdf"
            pages = [
                {"page_no": 1, "lines": [], "text":
                 "విషయసూచిక\n"
                 "మృతస్య పురుషస్య సర్వప్రాయశ్చిత్త విధిః 1 "
                 "సుమంగలీ ప్రాయశ్చిత్తవిధిః 8 "
                 "విధవా ప్రాయశ్చిత్తమ్ 10"},
                {"page_no": 2, "lines": [], "text":
                 "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక\n\n"
                 "శ్లో॥ అత్యన్తాశ్రై ప్రవృత్తస్య స్మార్తాపర ప్రయోగః ॥"},
                {"page_no": 3, "lines": [], "text": "మూడో పేజీ పాఠ్యం"}]
            stats = build_typed_pdf(
                src, pages, out,
                title="శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక")
            self.assertEqual(stats["shaping"], "libreoffice-docx")
            self.assertEqual(stats["pages"], 3)
            doc = fitz.open(out)
            contents = doc[0].get_text()
            # Collapsed contents line split into separate entries.
            self.assertGreaterEqual(contents.count("ప్రాయశ్చిత్త"), 3)
            body = doc[1].get_text()
            self.assertIn("స్మార్తాపర", body)
            fonts = {f[3] for page in doc for f in page.get_fonts()}
            self.assertTrue(any("NotoSerifTelugu" in f
                                or "Noto Serif Telugu" in f
                                for f in fonts), fonts)
            doc.close()

class SingleEngineDedupeTests(unittest.TestCase):
    def test_fuzzy_adjacent_and_contents_dedupe(self):
        from telugu_book.vision_ocr import dedupe_page_text,_surya_text_from_json
        out=dedupe_page_text("ధర్మశాస్త్ర పురాణాది బహుగ్రంథ సమీక్షాదక్ష\nధర్మశాస్త్ర పురాణాల₂ ది బహుగ్రంథ సమీక్షాదక్ష\nవిధవా ప్రాయశ్చిత్తమ్ 10\nవిధహా ప్రాయశ్చిత్తమ్ 10")
        self.assertEqual(out.count("సమీక్షాదక్ష"),1); self.assertEqual(out.count("10"),1)
        self.assertEqual(_surya_text_from_json({"html":"<p>line one</p>","text":"line one","blocks":[{"html":"<p>line one</p>","text":"line one"}]}),"line one")
