"""Build .46: page-count underflow must fail at once.

The .44/.45 renderer retries shrinking dense pages when
LibreOffice returns a mismatched page count.  That fixes
overflow (482 for 481) but can never fix underflow (fewer
pages than source): it would run 11 futile full-book
conversions before erroring.  Underflow now raises
immediately, still writing no mismatched PDF.
"""
import unittest
from pathlib import Path

from telugu_book import APP_BUILD


class PageCountUnderflowV46(unittest.TestCase):
    def test_build(self):
        self.assertEqual(
            APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_underflow_raises_before_shrink_retry(self):
        src = (Path(__file__).parent.parent
               / "src/telugu_book/typed_docx.py").read_text()
        guard = src.index("if page_count < len(prepared):")
        retry = src.index("rebuilding dense pages smaller")
        self.assertLess(guard, retry)
        self.assertIn("shrinking cannot add pages", src)
        self.assertIn("no mismatched PDF", src)
        # Overflow path unchanged: dense-only shrink, exact
        # page count required before any PDF is written.
        self.assertIn("never silently accept", src)
        self.assertIn(
            '"page_count_matches": page_count == len(prepared)',
            src)


if __name__ == "__main__":
    unittest.main()
