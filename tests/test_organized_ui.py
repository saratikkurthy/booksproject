"""Organized navigation: grouped sidebar, Tools collapsed, mobile 4+More.

Every existing view stays reachable exactly once from the sidebar;
the approved simple Home (two big choices) is unchanged.
"""
import re
import unittest

from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML

VIEWS = ['dashboard', 'jobs', 'log', 'telemetry', 'new', 'scanned',
         'chat', 'review', 'library', 'productivity', 'studio',
         'downloads', 'settings', 'help']


def sidebar():
    return INDEX_HTML.split('class="menu"')[1].split('</nav>')[0]


class OrganizedNavTests(unittest.TestCase):
    def test_build_marker(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_sidebar_grouped_order_each_view_once(self):
        nav = re.findall(r'data-nav="([a-z]+)"', sidebar())
        self.assertEqual(nav, VIEWS)
        self.assertEqual(len(nav), len(set(nav)))

    def test_group_labels_and_plain_names(self):
        labels = re.findall(r'navlabel">([^<]+)', sidebar())
        self.assertEqual(labels, ['Home', 'My Books', 'Progress',
                                  'Telemetry', 'Telugu Book',
                                  'Text PDF only', 'Chat', 'Review',
                                  'Tools', 'Library', 'Productivity',
                                  'Book Studio', 'Downloads', 'Settings',
                                  'Help'])
        groups = re.findall(r'navgroup">([^<]+)', INDEX_HTML)
        self.assertEqual(groups, ['Telemetry', 'Create', 'Read &amp; Chat'])
        # Create group sits above Telugu Book/Text PDF; Read & Chat above Chat.
        menu = sidebar()
        self.assertLess(menu.index('>Create<'), menu.index('data-nav="new"'))
        self.assertLess(menu.index('data-nav="scanned"'),
                        menu.index('Read &amp; Chat'))
        self.assertLess(menu.index('Read &amp; Chat'),
                        menu.index('data-nav="chat"'))

    def test_tools_collapsed_but_reachable(self):
        menu = sidebar()
        self.assertIn('id="toolsToggle"', menu)
        self.assertIn('aria-expanded="false"', menu)
        self.assertIn('<div id="toolsNav" hidden>', menu)
        tools = menu.split('id="toolsNav"')[1].split('navdivider')[0]
        self.assertEqual(re.findall(r'data-nav="([a-z]+)"', tools),
                         ['library', 'productivity', 'studio', 'downloads'])
        # Telemetry is top-level/always visible, never inside collapsed Tools.
        self.assertNotIn('data-nav="telemetry"', tools)
        self.assertLess(menu.index('data-nav="log"'),
                        menu.index('data-nav="telemetry"'))
        self.assertLess(menu.index('data-nav="telemetry"'),
                        menu.index('>Create<'))
        # Opening a Tools page expands the group; toggle flips it.
        self.assertIn("TOOLS_VIEWS=['library','productivity','studio',"
                      "'downloads']", INDEX_HTML)
        self.assertIn("if(TOOLS_VIEWS.includes(name))setToolsOpen(true)",
                      INDEX_HTML)
        self.assertIn("$('toolsToggle').onclick", INDEX_HTML)
        self.assertIn("activeNav.scrollIntoView({block:'nearest'})",
                      INDEX_HTML)
        self.assertIn("'telemetry'", INDEX_HTML)
        self.assertIn("showView('telemetry')", INDEX_HTML)

    def test_every_view_still_exists(self):
        for view in VIEWS:
            self.assertIn(f'id="view-{view}" data-view="{view}"', INDEX_HTML)
        self.assertIn("const VIEWS=[", INDEX_HTML)

    def test_mobile_bottom_nav_four_plus_more(self):
        bottom = INDEX_HTML[INDEX_HTML.rfind('class="bottomnav"'):]
        bottom = bottom.split('</nav>')[0]
        buttons = re.findall(r'<button type="button"[^>]*>', bottom)
        self.assertEqual(len(buttons), 5)
        self.assertEqual(re.findall(r'data-go="([a-z]+)"', bottom),
                         ['dashboard', 'jobs', 'chat'])
        self.assertIn('id="bottomCreate"', bottom)
        self.assertIn('id="bottomMore"', bottom)
        for label in ('Home', 'My Books', 'Create', 'Chat', 'More'):
            self.assertIn(f'</span>{label}</button>', bottom, label)
        # More opens the full grouped sidebar drawer.
        self.assertIn("$('bottomMore').onclick=()=>document.body"
                      ".classList.add('nav-open')", INDEX_HTML)

    def test_create_sheet_two_choices(self):
        sheet = INDEX_HTML.split('id="createSheet"')[1].split(
            'id="shortcutModal"')[0]
        self.assertIn('What do you want to create?', sheet)
        self.assertIn('1. Telugu Book', sheet)
        self.assertIn('2. Scanned PDF → Text PDF only', sheet)
        self.assertIn('data-go="new"', sheet)
        self.assertIn('data-go="scanned"', sheet)
        self.assertIn('id="createCancel"', sheet)
        # Topbar primary action and mobile Create both open it.
        self.assertIn('id="topCreate"', INDEX_HTML)
        self.assertIn('＋ Create', INDEX_HTML)
        self.assertIn("$('topCreate').onclick=openCreateSheet", INDEX_HTML)
        self.assertIn("$('bottomCreate').onclick=openCreateSheet",
                      INDEX_HTML)

    def test_no_duplicate_page_headings(self):
        for dup in ('<h2>Library — all your books</h2>',
                    '<h2>Productivity — read, search, study, automate</h2>',
                    '<h2>Book Studio — creation &amp; processing</h2>',
                    '<h2>Scanned PDF → Text PDF</h2>',
                    '<h2>Find help &amp; getting started</h2>'):
            self.assertNotIn(dup, INDEX_HTML, dup)
        # One consistent header: topbar title + subtitle per view.
        self.assertIn("dashboard:'Home'", INDEX_HTML)
        self.assertIn("new:'New Telugu Book'", INDEX_HTML)
        self.assertIn("scanned:'Text PDF only'", INDEX_HTML)

    def test_simple_home_unchanged(self):
        dash = INDEX_HTML.split('id="view-dashboard"')[1].split(
            'id="view-library"')[0]
        self.assertLess(dash.index('bigchoices'), dash.index('currentjob'))
        self.assertIn('1. Telugu Book', dash)
        self.assertIn('2. Scanned PDF → Text PDF only', dash)


if __name__ == '__main__':
    unittest.main()
