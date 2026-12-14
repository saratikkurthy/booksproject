"""Drastic simplification: two choices, one current-job sentence.

Screenshot-like assertions on the rendered HTML structure: what a
user sees first on Home / My Books, and what is hidden in Details.
"""
import unittest

from telugu_book.web import INDEX_HTML


def section(view_id, next_id):
    return INDEX_HTML.split(f'id="{view_id}"')[1].split(
        f'id="{next_id}"')[0]


class SimpleHomeTests(unittest.TestCase):
    def setUp(self):
        self.dash = section("view-dashboard", "view-library")

    def test_two_big_choices_first(self):
        self.assertIn('class="bigchoices"', self.dash)
        self.assertIn("1. Telugu Book", self.dash)
        self.assertIn("Slow — large books can take days", self.dash)
        self.assertIn("2. Scanned PDF → Text PDF only", self.dash)
        self.assertIn("Fast — minutes to about an hour", self.dash)
        self.assertIn("No translation, no meanings, no images", self.dash)
        # Choices before current job before Details.
        self.assertLess(self.dash.index("bigchoices"),
                        self.dash.index("currentjob"))
        self.assertLess(self.dash.index("currentjob"),
                        self.dash.index("Details — stats"))

    def test_no_hero_or_stats_outside_details(self):
        visible = self.dash.split("Details — stats")[0]
        for gone in ("hero-grid", "heropanel", "statgrid",
                     "Book queue", "Library at a glance",
                     "Recent books", "Make a Telugu book",
                     "Your current book"):
            self.assertNotIn(gone, visible, gone)
        details = self.dash.split("Details — stats")[1]
        for kept in ("statgrid", "Book queue", "Recent books",
                     'id="dashTotal"', 'id="queueList"'):
            self.assertIn(kept, details, kept)

    def test_current_job_plain_sentence_one_primary(self):
        for marker in ('id="dashSelected"', 'id="dashNext"',
                       'id="dashWaiting"', 'id="dashActions"',
                       "function currentJobSentence",
                       "function whatNextText",
                       "function waitingText",
                       "function primaryActionHtml",
                       "is running —", "% done",
                       "What happens next:"):
            self.assertIn(marker, INDEX_HTML, marker)
        # Exactly one primary action rendered for the current job.
        self.assertIn("$('dashActions').innerHTML=primaryActionHtml(cur)",
                      INDEX_HTML)

    def test_waiting_sentence_names_both_jobs(self):
        self.assertIn(
            "starts after “${run.title}” stops or finishes",
            INDEX_HTML)
        self.assertIn("Only one job runs at a time", INDEX_HTML)
        self.assertIn("Cancel waiting job", INDEX_HTML)


class SimpleMyBooksTests(unittest.TestCase):
    def setUp(self):
        self.jobs = section("view-jobs", "view-log")

    def test_sentence_first_stages_in_details(self):
        self.assertIn('id="jobSentence"', self.jobs)
        self.assertIn('id="jobWaiting"', self.jobs)
        self.assertNotIn("Selected job progress", self.jobs)
        visible = self.jobs.split("Details — stages")[0]
        for gone in ('id="stages"', 'id="stats"',
                     "Regenerate images", "Delete job",
                     "Convert source to Text PDF"):
            self.assertNotIn(gone, visible, gone)
        details = self.jobs.split("Details — stages")[1]
        for kept in ('id="stages"', 'id="stats"',
                     "Regenerate images", "Delete job"):
            self.assertIn(kept, details, kept)
        # Resume + Stop are the only always-visible actions.
        self.assertIn('id="resume"', visible)
        self.assertIn('id="stopImages"', visible)

    def test_job_card_one_primary_plus_more_no_chips(self):
        card = INDEX_HTML.split("function jobCard")[1].split(
            "function renderDashboard")[0]
        self.assertIn("primaryActionHtml(j)", card)
        self.assertIn("More…", card)
        self.assertIn("currentJobSentence(j)", card)
        self.assertIn("waitingText(j)", card)
        for gone in ("jobmeta", "badge(j.status)", "jobcover",
                     "chip("):
            self.assertNotIn(gone, card, gone)


if __name__ == "__main__":
    unittest.main()
