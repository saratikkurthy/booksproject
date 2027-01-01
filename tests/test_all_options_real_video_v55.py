from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def test_all_options_menu():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty"
    web = (ROOT/"src/telugu_book/web.py").read_text(encoding="utf-8")
    for s in ['data-nav="new"','data-nav="scanned"','data-nav="video"','data-nav="jobs"',
              'data-nav="telemetry"','data-go="video"','id="view-video"',
              "3. Real Video from Telugu script","127.0.0.1:8770"]:
        assert s in web, s
    assert (ROOT/"video/app.py").exists()
    assert "no cartoon" in (ROOT/"video/app.py").read_text(encoding="utf-8").lower()
