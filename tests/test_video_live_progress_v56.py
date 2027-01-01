import importlib.util, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_app", ROOT / "video/app.py")
app = importlib.util.module_from_spec(spec); sys.modules["video_app"] = app; spec.loader.exec_module(app)

def test_build_and_ui_progress_elements():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty"
    assert app.BUILD == APP_BUILD
    for s in ['id="status"', 'id="barfill"', 'id="meta"', "ETA", "scene ",
              "elapsed", "updates every second"]:
        assert s in app.PAGE, s

def test_progress_heartbeat_and_line():
    logs, snaps = [], []
    with app.Progress(logs.append, emit=snaps.append,
                      heartbeat_seconds=0.03, log_seconds=0.03) as p:
        p.update(percent=5, stage="Downloading AI video model", scenes=2,
                 eta_seconds=None, force_log=True)
        time.sleep(0.12)
    assert len(snaps) >= 3
    assert any("Progress 5%" in x and "ETA estimating" in x for x in logs)
    assert snaps[-1]["elapsed_seconds"] > 0

def test_make_video_progress_stages_scenes_eta(tmp_path, monkeypatch):
    script = tmp_path / "script.txt"
    script.write_text("ఆలయంలో దీపం వెలుగుతోంది.\n\nనది ఒడ్డున సూర్యోదయం.\n", encoding="utf-8")
    class FakeModel:
        def __init__(self, model): pass
        def clip(self, prompt, dur, w, h, out, seed, log, progress=None,
                 scene_index=1, scene_total=1, percent_from=22, percent_to=90, preset="balanced"):
            progress.update(percent=percent_from, stage="Generating scene",
                            scene=scene_index, scenes=scene_total,
                            detail="diffusion step 25/50", eta_seconds=30)
            time.sleep(0.06)
            Path(out).write_bytes(b"clip")
    monkeypatch.setattr(app, "VideoModel", FakeModel)
    monkeypatch.setattr(app, "narration_preflight", lambda log: True)
    monkeypatch.setattr(app, "synthesize_narration", lambda text, out, log: Path(out).write_bytes(b"w"*5000))
    monkeypatch.setattr(app, "ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(app, "run", lambda cmd, log, **kw: Path(cmd[-1]).write_bytes(b"mp4"))
    logs, snaps = [], []
    result = app.make_video(script, tmp_path / "out.mp4", duration=20,
                            log=logs.append, progress_emit=snaps.append,
                            heartbeat_seconds=0.03, checkpoint_root=tmp_path / "ckpt", verify=False)
    assert result["scenes"] == 4  # 20s split into ~6s shots, no looping
    percents = [s["percent"] for s in snaps]
    assert percents == sorted(percents) and percents[-1] == 100
    stages = [s["stage"] for s in snaps]
    for stage in ["Reading Telugu script", "Generating scene", "Scene ready",
                  "Joining scenes", "Adding Telugu narration, music and subtitles", "Done"]:
        assert stage in stages, stages
    assert any(s["scene"] == 4 and s["scenes"] == 4 for s in snaps)
    assert any(s["eta_seconds"] is not None for s in snaps)
    assert any("scene 4/4" in x and "elapsed" in x and "ETA" in x for x in logs)
