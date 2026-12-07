#!/usr/bin/env python3
"""Check extracted Sanskrit before spending an hour generating meanings.

Extracts the chosen pages exactly as the pipeline does (glyph-order
digital text, or OCR with --force-ocr), segments them, and prints the
first verses plus any orthographically impossible Devanagari sequences
(dropped conjunct consonants, duplicated matras). No LLM calls, no
checkpoints written, safe to run while a job is processing.

Examples:
  python3 scripts/check_extraction.py varuna_purana.pdf --pages 1-2
  python3 scripts/check_extraction.py varuna_purana.pdf --pages 1-2 --force-ocr

Exit code 2 means damage was found: do not start generation from this
extraction; try --force-ocr, or send this output back for diagnosis.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.pdf_pages import (
    digital_text, extraction_damage, ocr_image, parse_page_range,
    pdf_page_count, preprocess, render_page)
from telugu_book.segmentation import segment_pages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_pdf", type=Path)
    parser.add_argument("--pages", default="1-2",
                        help='Page range, e.g. "1-2" (default)')
    parser.add_argument("--max-verses", type=int, default=12,
                        help="Verses to print (default 12)")
    parser.add_argument("--force-ocr", action="store_true",
                        help="OCR the rendered page instead of using the "
                             "digital text layer")
    parser.add_argument("--ocr-langs", default="san+hin")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    total = pdf_page_count(args.input_pdf)
    pages = parse_page_range(args.pages, total)
    raw_pages: list[tuple[int, str]] = []
    damaged = False
    for page_no in pages:
        if args.force_ocr:
            image = render_page(args.input_pdf, page_no, args.dpi)
            parts = preprocess(image, "auto", True)
            text = "\n".join(
                ocr_image(part, args.ocr_langs) for part in parts)
            source = "OCR (forced)"
        else:
            text = digital_text(args.input_pdf, page_no)
            source = "digital text layer" if text else "no digital text"
        damage = extraction_damage(text)
        damaged = damaged or bool(damage)
        print(f"page {page_no}: {source}, {len(text)} chars, "
              f"damage={damage or 'none'}")
        raw_pages.append((page_no, text))

    chapters, verses = segment_pages(raw_pages)
    print(f"\n{len(chapters)} chapter(s), {len(verses)} segment(s)")
    for chapter in chapters:
        count = sum(1 for v in verses if v.chapter_index == chapter.index)
        print(f"  chapter {chapter.index}: {chapter.title_devanagari} "
              f"({count} segments)")
    for verse in verses[:args.max_verses]:
        print(f"\n[{verse.chapter_index}.{verse.number}] "
              f"{verse.devanagari}")
        damage = extraction_damage(verse.devanagari)
        if damage:
            damaged = True
            print(f"  DAMAGE: {damage}")
    if damaged:
        print("\nWARNING: extracted Sanskrit is damaged. Do not generate "
              "meanings from it; try --force-ocr or send this output back.")
        return 2
    print("\nNo impossible Devanagari sequences found. Still read the "
          "verses above against the printed page before a full run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
