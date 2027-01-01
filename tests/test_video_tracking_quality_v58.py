import importlib.util, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_app58", ROOT / "video/app.py")
app = importlib.util.module_from_spec(spec); sys.modules["video_app58"] = app; spec.loader.exec_module(app)

def test_build_dashboard_and_quality_prompts():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty" == app.BUILD
    for s in ['id="dash"','id="dStage"','id="dStep"','id="dSpeed"','id="dEta"',
              'id="scenes"',"preview frames","Download detailed log","api/preview/","api/log/"]:
        assert s in app.PAGE, s
    prompt = app.build_prompt(app.Scene("","ఆలయంలో దీపం","ఆత్మ జ్ఞానం గురువు"), 2)
    for s in ["photorealistic live-action","ARRI","anatomically correct hands",
              "authentic South Indian","tracking shot"]:
        assert s in prompt, prompt
    for s in ["cartoon","morphing","frozen frame","slideshow"]:
        assert s in app.NEGATIVE
    assert app.PRESETS["balanced"]["guidance"] == 5.5
    assert app.PRESETS["quality"]["guidance"] == 6.0
    assert app.PRESETS["quality"]["crf"] < app.PRESETS["balanced"]["crf"]

def test_detailed_log_progress_json_previews_resume(tmp_path, monkeypatch):
    script = tmp_path / "s.txt"
    script.write_text("ఆలయంలో దీపం.\n\nనది ఒడ్డున సూర్యోదయం.\n", encoding="utf-8")
    calls = []
    class FakeModel:
        def __init__(self, model): pass
        def clip(self, prompt, dur, w, h, out, seed, log, progress=None,
                 scene_index=1, scene_total=1, percent_from=22, percent_to=90, preset="balanced"):
            calls.append(scene_index)
            progress.update(percent=percent_from, stage="Generating scene",
                            scene=scene_index, scenes=scene_total, step=10, steps=20,
                            speed="2.0 steps/min (30.0s/step)", eta_seconds=60)
            Path(out).write_bytes(b"x" * 20000)
    monkeypatch.setattr(app, "VideoModel", FakeModel)
    monkeypatch.setattr(app, "narration_preflight", lambda log: True)
    monkeypatch.setattr(app, "synthesize_narration", lambda text, out, log: Path(out).write_bytes(b"w"*5000))
    monkeypatch.setattr(app, "ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(app, "run", lambda cmd, log, **kw: Path(cmd[-1]).write_bytes(b"y" * 20000))
    ckpt = tmp_path / "ckpt"; snaps = []
    r = app.make_video(script, tmp_path / "o.mp4", duration=60, log=lambda m: None,
                       progress_emit=snaps.append, heartbeat_seconds=10, checkpoint_root=ckpt, verify=False)
    log_text = (ckpt / "video.log").read_text(encoding="utf-8")
    assert "prompt:" in log_text and "Detailed log file:" in log_text
    assert "Progress" in log_text and "step 10/20" in log_text
    snap = json.loads((ckpt / "progress.json").read_text(encoding="utf-8"))
    assert snap["percent"] == 100 and snap["scenes_done"] == 10
    assert snap["scene_states"][0]["status"] == "done"
    assert (ckpt / "preview-000.jpg").exists() and (ckpt / "preview-001.jpg").exists()
    assert len(r["previews"]) == 10 and r["previews"][0] == "preview-000.jpg"
    assert any(s.get("speed") for s in snaps)
    app.make_video(script, tmp_path / "o2.mp4", duration=60, log=lambda m: None,
                   heartbeat_seconds=10, checkpoint_root=ckpt, verify=False)
    assert calls == list(range(1, 11))  # resume reuses all 10 shots
