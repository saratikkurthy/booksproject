import importlib.util, json, re, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_app61", ROOT / "video/app.py")
app = importlib.util.module_from_spec(spec); sys.modules["video_app61"] = app; spec.loader.exec_module(app)

def test_build_and_make_button_script_is_valid_js():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty" == app.BUILD
    js = re.search(r"<script>(.*)</script>", app.PAGE, re.S).group(1)
    # Regression: a literal newline inside join('...') killed the whole
    # script, so clicking Make did nothing at all.
    assert "join('\\n')" in js
    assert "join('\n')" not in js
    assert "window.onerror" in js  # errors visible, never silent
    assert "Choose a script first" in js
    assert 'type="button" id="go"' in app.PAGE
    assert "Previous videos" in app.PAGE and "api/previous" in js
    assert "api/resume" in js and "pollJob" in js
    node = shutil.which("node")
    if node:
        f = ROOT / "tests" / "_v61.js"; f.write_text(js)
        try:
            r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
        finally:
            f.unlink(missing_ok=True)

def test_previous_list_and_resume_script_match(tmp_path):
    data = tmp_path / "web-data"; data.mkdir()
    script = data / "abc123-script.txt"
    script.write_text("ఆలయంలో దీపం.\n\nనది ఒడ్డున సూర్యోదయం.\n", encoding="utf-8")
    ck = app.checkpoint_dir(script, 60, "16:9", "balanced", app.DEFAULT_MODEL, True)
    ckdir = data / "video-checkpoints" / ck.name; ckdir.mkdir(parents=True)
    (ckdir / "job.json").write_text(json.dumps(
        {"title": "ఆత్మ జ్ఞానం", "scenes": 2, "duration": 60, "aspect": "16:9",
         "preset": "balanced", "model": app.DEFAULT_MODEL, "subtitles": True,
         "build": app.BUILD}),
        encoding="utf-8")
    for i in range(2):
        (ckdir / f"seg-{i:03d}.mp4").write_bytes(b"y" * 20000)
    prev = app.previous_videos(data)
    assert len(prev) == 1
    assert prev[0]["scenes_done"] == 2 and prev[0]["scenes"] == 2
    assert prev[0]["can_resume"] is True and prev[0]["download"] == ""
    assert "Resume finishes it" in prev[0]["status"]
    assert app.find_script_for_checkpoint(ckdir, json.loads((ckdir/"job.json").read_text()), data) == script
