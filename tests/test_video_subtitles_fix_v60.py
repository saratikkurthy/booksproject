import importlib.util, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_app60", ROOT / "video/app.py")
app = importlib.util.module_from_spec(spec); sys.modules["video_app60"] = app; spec.loader.exec_module(app)

def test_build_and_named_filename_filter():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty" == app.BUILD
    f = app.subtitles_filter()
    assert f.startswith("subtitles=filename=subs.srt:force_style='")
    assert "/Users/" not in f and "subtitles=/" not in f  # no absolute path in filter
    src = (ROOT / "video/app.py").read_text()
    assert "subtitles={srt_path}" not in src
    assert "render_subtitle_png" in src and "quality_check" in src  # burned+verified, never silent

def test_real_ffmpeg_burns_telugu_subtitles(tmp_path):
    (tmp_path / "subs.srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nనమస్కారం\n", encoding="utf-8")
    out = tmp_path / "out.mp4"
    app.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=832x480:d=2:r=24",
             "-f", "lavfi", "-i", "sine=frequency=130.81:sample_rate=44100",
             "-vf", app.subtitles_filter(), "-map", "0:v", "-map", "1:a", "-t", "1",
             "-c:v", "libx264", "-c:a", "aac", out], lambda m: None, cwd=tmp_path)
    assert out.stat().st_size > 1000

def test_resume_reuses_2_of_2_scenes(tmp_path, monkeypatch):
    script = tmp_path / "s.txt"
    script.write_text("ఆలయంలో దీపం.\n\nనది ఒడ్డున సూర్యోదయం.\n", encoding="utf-8")
    calls, filters = [], []
    class FakeModel:
        def __init__(self, model): pass
        def clip(self, *a, **k): calls.append(1); Path(a[4]).write_bytes(b"x" * 20000)
    def fake_run(cmd, log, cwd=None):
        filters.append(" ".join(str(c) for c in cmd))
        Path(cmd[-1]).write_bytes(b"y" * 20000)
    monkeypatch.setattr(app, "VideoModel", FakeModel)
    monkeypatch.setattr(app, "narration_preflight", lambda log: True)
    monkeypatch.setattr(app, "synthesize_narration", lambda text, out, log: Path(out).write_bytes(b"w"*5000))
    monkeypatch.setattr(app, "run", fake_run)
    ckpt = tmp_path / "ckpt"
    app.make_video(script, tmp_path / "o.mp4", duration=60, log=lambda m: None,
                   heartbeat_seconds=10, checkpoint_root=ckpt, verify=False)
    assert len(calls) == 10  # 60s = 10 shots, no looping
    assert any("overlay=0:0" in f for f in filters)  # Pillow-burned subtitles
    logs = []
    app.make_video(script, tmp_path / "o2.mp4", duration=60, log=logs.append,
                   heartbeat_seconds=10, checkpoint_root=ckpt, verify=False)
    assert len(calls) == 10  # all shots reused, zero regeneration
    assert any("checkpoints 10/10" in x for x in logs)
