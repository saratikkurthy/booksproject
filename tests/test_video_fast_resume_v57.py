import importlib.util, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_app57", ROOT / "video/app.py")
app = importlib.util.module_from_spec(spec); sys.modules["video_app57"] = app; spec.loader.exec_module(app)

def test_presets_faster_than_old_quality():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty" == app.BUILD
    assert app.DEFAULT_PRESET == "balanced"
    assert app.PRESETS["balanced"]["steps"] == 16
    assert app.PRESETS["fast"]["steps"] == 12
    assert app.PRESETS["quality"]["steps"] == 30
    assert app.preset_dims("16:9", "balanced") == (512, 288)
    assert app.preset_dims("16:9", "quality") == (832, 480)
    for s in ['id="preset"', "Balanced", "checkpointed", "reused"]:
        assert s in app.PAGE
    src = (ROOT / "video/app.py").read_text()
    assert 'device != "mps"' in src  # no CPU offload slowdown on M2 Max

def test_stop_resume_reuses_scene_checkpoints(tmp_path, monkeypatch):
    script = tmp_path / "s.txt"
    script.write_text("ఆలయంలో దీపం.\n\nనది ఒడ్డున సూర్యోదయం.\n", encoding="utf-8")
    calls = []
    class FakeModel:
        def __init__(self, model): pass
        def clip(self, prompt, dur, w, h, out, seed, log, progress=None,
                 scene_index=1, scene_total=1, percent_from=22, percent_to=90,
                 preset="balanced"):
            calls.append((scene_index, w, h, preset))
            Path(out).write_bytes(b"x" * 20000)
    monkeypatch.setattr(app, "VideoModel", FakeModel)
    monkeypatch.setattr(app, "narration_preflight", lambda log: True)
    monkeypatch.setattr(app, "synthesize_narration", lambda text, out, log: Path(out).write_bytes(b"w"*5000))
    monkeypatch.setattr(app, "ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(app, "run", lambda cmd, log, **kw: Path(cmd[-1]).write_bytes(b"y" * 20000))
    ckpt = tmp_path / "ckpt"
    r1 = app.make_video(script, tmp_path / "o.mp4", duration=60, log=lambda m: None,
                        heartbeat_seconds=10, checkpoint_root=ckpt, verify=False)
    assert len(calls) == 10 and calls[0] == (1, 512, 288, "balanced")  # 60s = 10 shots
    # Simulate stop + rerun same script/settings: no scene regenerated.
    logs = []
    r2 = app.make_video(script, tmp_path / "o2.mp4", duration=60, log=logs.append,
                        heartbeat_seconds=10, checkpoint_root=ckpt, verify=False)
    assert len(calls) == 10  # resume regenerates nothing
    assert r1["preset"] == r2["preset"] == "balanced"
    assert any("reused from checkpoint" in x for x in logs)
    assert any("checkpoints 10/10" in x for x in logs)
