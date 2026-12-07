import re
import unittest
from collections import Counter

from telugu_book.web import INDEX_HTML

VIEWS = ["dashboard", "new", "jobs", "log", "review", "chat",
         "downloads", "settings", "help"]


class WebMenuTests(unittest.TestCase):
    def test_sidebar_menu_and_sections(self):
        for view in VIEWS:
            self.assertIn(f'data-nav="{view}"', INDEX_HTML, view)
            self.assertIn(f'id="view-{view}" data-view="{view}"', INDEX_HTML, view)
        for label in ("Dashboard", "New Book", "Books / Jobs", "Live Log",
                      "Review", "Chat", "Downloads", "Settings", "Help"):
            self.assertIn(label, INDEX_HTML, label)

    def test_hash_routing(self):
        self.assertIn("function showView(name)", INDEX_HTML)
        self.assertIn("location.hash", INDEX_HTML)
        self.assertIn("hashchange", INDEX_HTML)
        self.assertIn("history.pushState", INDEX_HTML)
        self.assertIn("data-go=", INDEX_HTML)
        self.assertIn('id="menuToggle"', INDEX_HTML)
        self.assertIn('id="sidebar"', INDEX_HTML)

    def test_dashboard_cards(self):
        for element_id in ("dashTotal", "dashRunning", "dashDone",
                           "dashFailed", "dashSelected", "dashJobs"):
            self.assertIn(f'id="{element_id}"', INDEX_HTML, element_id)
        self.assertIn("function renderDashboard()", INDEX_HTML)

    def test_ids_unique_and_core_controls_kept(self):
        ids = re.findall(r'id="([^"]+)"', INDEX_HTML)
        dupes = [i for i, c in Counter(ids).items() if c > 1]
        self.assertEqual(dupes, [])
        for element_id in ("pdfFile", "pdfUrl", "process", "jobs", "log",
                           "verses", "verseSearch", "chat", "question",
                           "ask", "downloads", "resume", "addPages",
                           "health", "accessCard", "model", "workers"):
            self.assertIn(f'id="{element_id}"', INDEX_HTML, element_id)


if __name__ == "__main__":
    unittest.main()


class WebJobListTests(unittest.TestCase):
    def test_no_duplicate_section_headings(self):
        for dup in ("<h2>Dashboard</h2>", "<h2>New Book</h2>",
                    "<h2>Books / Jobs</h2>", "<h2>Books / jobs</h2>",
                    "<h2>Live Log</h2>", "<h2>Live log</h2>",
                    "<h2>Review</h2>", "<h2>Chat</h2>",
                    "<h2>Downloads</h2>", "<h2>Help</h2>",
                    "<h2>New book</h2>"):
            self.assertNotIn(dup, INDEX_HTML, dup)
        self.assertIn('id="pageTitle"', INDEX_HTML)
        self.assertIn('id="pageSub"', INDEX_HTML)
        self.assertIn("VIEW_SUBS", INDEX_HTML)

    def test_job_cards_badges_progress_chips(self):
        for marker in ("jobtitle", "jobbar", "jobpct", "jobmeta",
                       ".chip.model", ".badge.interrupted",
                       ".job.selected", "jobgrid"):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_job_search_and_status_filters(self):
        self.assertIn('id="jobSearch"', INDEX_HTML)
        for f in ("all", "running", "done", "interrupted", "failed"):
            self.assertIn(f'data-job-filter="{f}"', INDEX_HTML, f)
        self.assertIn("function renderJobs()", INDEX_HTML)
        self.assertIn("function jobMatches(j)", INDEX_HTML)
