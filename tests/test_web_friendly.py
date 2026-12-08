import unittest

from telugu_book.web import INDEX_HTML


class FriendlyUiTests(unittest.TestCase):
    def test_dashboard_primary_action_and_next_step(self):
        for marker in ("Start a New Book", 'id="dashNext"',
                       'id="dashActions"', 'id="dashHealth"',
                       "function plainStatus", "function nextStepText",
                       "Your current book", "Recent books"):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_new_book_wizard_source_cards_summary_validation(self):
        for marker in ("wizardsteps", "sourcecards", "Where is your book?",
                       "Language &amp; pages", "Model, images &amp; start",
                       'id="startSummary"', 'id="wizardError"',
                       "function updateSummary", "Sample first (recommended)",
                       "Start making my Telugu book",
                       "Force OCR"):
            self.assertIn(marker, INDEX_HTML, marker)
        # Wizard order: source before language before model/start.
        self.assertLess(INDEX_HTML.index("Where is your book?"),
                        INDEX_HTML.index("stephead\"><span class=\"step\">2"))
        self.assertLess(INDEX_HTML.index("stephead\"><span class=\"step\">2"),
                        INDEX_HTML.index("stephead\"><span class=\"step\">3"))

    def test_job_cards_primary_action_and_menu(self):
        for marker in ("jobactions", "jobmenu", "Download PDF",
                       "View progress", "Regenerate images / bhavam",
                       "verses/paragraphs"):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_progress_plain_header_autoscroll_toast_copy(self):
        for marker in ('id="logStatus"', 'id="autoScroll"',
                       "logline-error", 'id="toast"', "function toast",
                       "Copy code", "prefers-reduced-motion",
                       "bottomnav", "My Books", "Progress"):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_defaults_kept(self):
        self.assertIn("gemma4:31b", INDEX_HTML)
        self.assertIn("qwen3:32b-q4_K_M", INDEX_HTML)
        self.assertIn('<option selected>4</option>', INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
