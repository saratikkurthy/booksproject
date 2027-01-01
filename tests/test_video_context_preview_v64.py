import importlib.util, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_app64", ROOT / "video/app.py")
app = importlib.util.module_from_spec(spec); sys.modules["video_app64"] = app; spec.loader.exec_module(app)

def test_stronger_default_model_and_settings():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty" == app.BUILD
    assert app.DEFAULT_MODEL_KEY == "wan2.2-5b"
    cfg = app.VIDEO_MODELS["wan2.2-5b"]
    assert cfg["id"] == "Wan-AI/Wan2.2-TI2V-5B-Diffusers" and cfg["fps"] == 24
    assert cfg["max_frames"] == 121 and cfg["vae_fp32"]
    assert "DRAFT only" in app.VIDEO_MODELS["wan-1.3b"]["label"]
    assert app.PRESETS["balanced"]["steps"] == 20
    assert app.preset_dims("9:16", "balanced") == (288, 512)
    assert app.PRESETS["quality"]["steps"] == 32
    assert 'value="wan2.2-5b" selected' in app.PAGE
    assert "Preview approval gate" in app.PAGE and 'id="preview"' in app.PAGE
    assert 'id="go" disabled' in app.PAGE

def test_single_context_action_not_keyword_soup():
    pr = app.build_shot_prompt(app.Scene("", "", "తాడు పాము కాదు అద్దం ప్రతిబింబం ఋతువులు"), 1)
    assert "coiled rope" in pr and "cobra" not in pr and "seasons changing" not in pr
    planned = {"prompt_en": "A seeker kneels and touches a coiled rope, temple hall, slow push-in"}
    pr2 = app.build_shot_prompt(app.Scene("", "", "తాడు"), 2, planned)
    assert pr2.startswith("A seeker kneels") and "photorealistic" in pr2

def test_llm_plan_and_fallback(monkeypatch):
    shots = [app.Scene("", "", "ఆత్మ జ్ఞానం"), app.Scene("", "", "తాడు పాము")]
    monkeypatch.setattr(app, "_ollama_plan", lambda s, d, log: [
        {"action": "meditates", "prompt_en": "seeker meditates"},
        {"action": "rope", "prompt_en": "seeker sees rope"}])
    plan, src = app.plan_shots(shots, [6, 6], lambda m: None)
    assert src == "local-llm" and plan[1]["action"] == "rope"
    monkeypatch.setattr(app, "_ollama_plan", lambda s, d, log: None)
    plan, src = app.plan_shots(shots, [6, 6], lambda m: None)
    assert src == "keyword" and all(x["prompt_en"] for x in plan)

def test_preview_only_generates_one_shot(tmp_path, monkeypatch):
    script = tmp_path / "s.txt"
    script.write_text("ఆత్మ జ్ఞానం గురువు నేర్పాడు. " * 5 + "\n", encoding="utf-8")
    calls = []
    class FakeModel:
        def __init__(self, model): pass
        def clip(self, prompt, dur, w, h, out, seed, log, progress=None,
                 scene_index=1, scene_total=1, percent_from=22, percent_to=90, preset="balanced"):
            calls.append((prompt, seed))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                            f"testsrc2=s={w}x{h}:r=24:d=2", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(out)], check=True)
    monkeypatch.setattr(app, "VideoModel", FakeModel)
    monkeypatch.setattr(app, "narration_preflight", lambda log: True)
    monkeypatch.setattr(app, "_ollama_plan", lambda s, d, log: None)
    r = app.make_video(script, tmp_path / "o.mp4", duration=60, log=lambda m: None,
                       heartbeat_seconds=10, checkpoint_root=tmp_path / "ckpt",
                       preview_only=True)
    assert r["preview_only"] and Path(r["output"]).exists()
    assert len(calls) == 1  # gate: full video NOT generated
    assert (tmp_path / "ckpt" / "plan.json").exists()
