import unittest

from telugu_book.web import INDEX_HTML, LOGIN_HTML


class VisualLayoutTests(unittest.TestCase):
    def test_app_shell_sidebar_topbar(self):
        for marker in ("linear-gradient(180deg,#101d4d,#1b2f73",
                       'class="topnew"', "＋ New Book",
                       'id="sideHealth"', "Setup ready",
                       'id="topJobPill"', ".navitem.active",
                       "linear-gradient(135deg,var(--blue),var(--violet))"):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_svg_icons_no_emoji_nav(self):
        self.assertIn('<span class="navicon"><svg', INDEX_HTML)
        self.assertIn('<span class="bicon"><svg', INDEX_HTML)
        self.assertIn('<span class="srcicon"><svg', INDEX_HTML)
        for emoji in ("📄", "🔗", "🌐"):
            self.assertNotIn(emoji, INDEX_HTML)

    def test_dashboard_two_choices_current_job_stats_in_details(self):
        for marker in ("bigchoices", "1. Telugu Book",
                       "2. Scanned PDF → Text PDF only", "currentjob",
                       'id="dashProgressFill"', 'id="dashProgressText"',
                       'id="dashUnits"', 'id="dashImages"',
                       "Verses / paragraphs", "Failed / flagged",
                       "images_generated_or_reused"):
            self.assertIn(marker, INDEX_HTML, marker)
        # Two choices + current job before stats (inside Details).
        self.assertLess(INDEX_HTML.index("bigchoices"),
                        INDEX_HTML.index("statgrid"))

    def test_book_cards_plain_sentence(self):
        for marker in ("jobtitle", "jobstatus",
                       "currentJobSentence(j)"):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_wizard_stepper_and_sticky_action_bar(self):
        for marker in ("wizardsteps", "stickybar", "srcicon",
                       ".sourcecards button.active"):
            self.assertIn(marker, INDEX_HTML, marker)
        self.assertLess(INDEX_HTML.index('class="stickybar"'),
                        INDEX_HTML.index('id="process"'))

    def test_design_system_and_mobile(self):
        for marker in ("--shadow:0 6px 22px", "border-radius:var(--r)",
                       "@media(max-width:900px)", "@media(max-width:700px)",
                       ".bottomnav{display:flex!important}",
                       "prefers-reduced-motion", "backdrop-filter:blur(10px)"):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_login_card(self):
        self.assertIn('class="card"', LOGIN_HTML)
        self.assertIn("linear-gradient(150deg,#101d4d", LOGIN_HTML)


if __name__ == "__main__":
    unittest.main()
