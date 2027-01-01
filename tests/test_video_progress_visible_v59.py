"""v59: progress must be visible - no stale 8770 server, same-origin proxy,
immediate upload progress, no-cache, health build check."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_build_stamp():
    assert "2027-01-01.67-video-resume-honesty" in (
        ROOT / "video/app.py").read_text()
    assert "2027-01-01.67-video-resume-honesty" in (
        ROOT / "src/telugu_book/__init__.py").read_text()


def test_immediate_progress_and_polling():
    app = (ROOT / "video/app.py").read_text()
    # Status/bar set before the network request, upload % via XHR,
    # poll immediately (not after 1s), errors shown and retried.
    assert "Progress is visible IMMEDIATELY" in app
    assert "xhr.upload.onprogress" in app
    assert "tick();const poll=setInterval(tick,1000)" in app
    assert "Progress check failed" in app
    assert "cache:'no-store'" in app
    assert '"/api/health"' in app
    assert "no-store, no-cache" in app
    # Cache-bust query must not break job lookup.
    assert 'self.path.split("?")[0].rsplit("/", 1)[-1]' in app


def test_same_origin_proxy_no_stale_iframe():
    web = (ROOT / "src/telugu_book/web.py").read_text()
    assert 'iframe src="/video/?v=__APP_BUILD__"' in web
    assert "def proxy_video" in web
    assert 'path.startswith("/video/")' in web
    assert "http://127.0.0.1:8770\" title" not in web


def test_launchers_replace_stale_video_server():
    for name in ("run.sh", "Start Telugu Book.command"):
        t = (ROOT / name).read_text()
        assert "lsof -ti tcp:8770" in t, name
        assert "/api/health" in t, name
    ps1 = (ROOT / "run.ps1").read_text()
    assert "Get-NetTCPConnection -LocalPort 8770" in ps1
    bat = (ROOT / "Start Telugu Book.bat").read_text()
    assert "8770" in bat and "taskkill" in bat
