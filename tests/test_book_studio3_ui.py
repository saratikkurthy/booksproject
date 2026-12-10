"""Book Studio pack 3 UI wiring: tab labels, actions, studio3 import.

Static source checks against web.py only (no server, no import of the
web module), so this file is safe to run while pack 3 is being wired.
"""
import re
import unittest
from pathlib import Path

WEB_PY = Path(__file__).resolve().parents[1] / "src" / "telugu_book" / "web.py"

TAB_LABELS = (
    "Confidence & repair",
    "OCR compare",
    "Separation",
    "Summaries & quiz",
    "Transliteration",
    "Concordance",
    "Duplicates",
    "Readability",
    "Tables & figures",
    "Audio sync",
)

ACTIONS = (
    "confidence",
    "repair_plan",
    "ocr_compare",
    "separation",
    "separation_override",
    "summaries",
    "study_questions",
    "transliteration",
    "concordance",
    "duplicates",
    "readability",
    "tables_figures",
    "audio_manifest",
    "pronunciation_glossary",
)


class BookStudio3UiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = WEB_PY.read_text(encoding="utf-8")
        # Tab labels may be HTML-escaped in the page markup.
        cls.unescaped = cls.source.replace("&amp;", "&")

    def test_tab_labels_present(self):
        for label in TAB_LABELS:
            with self.subTest(label=label):
                self.assertTrue(
                    label in self.unescaped,
                    "tab label missing from web.py: %r" % label,
                )

    def test_actions_present(self):
        for action in ACTIONS:
            with self.subTest(action=action):
                self.assertTrue(
                    re.search(r"\b%s\b" % re.escape(action), self.source),
                    "studio action missing from web.py: %r" % action,
                )

    def test_studio3_imported(self):
        self.assertTrue(
            re.search(
                r"(?m)^\s*(?:from\s+[\w.]*\bstudio3\b[^\n]*\bimport\b"
                r"|import\s+[\w.]*\bstudio3\b"
                r"|from\s+\.\s+import\s+[^\n]*\bstudio3\b)",
                self.source,
            ),
            "studio3 import missing from web.py",
        )


if __name__ == "__main__":
    unittest.main()
