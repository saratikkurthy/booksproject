import importlib.util, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_app63", ROOT / "video/app.py")
app = importlib.util.module_from_spec(spec); sys.modules["video_app63"] = app; spec.loader.exec_module(app)

def test_benchmark_defaults_character_and_clean_narration():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty" == app.BUILD
    assert app.DEFAULT_ASPECT == "9:16" and app.ASPECTS["9:16"] == (576, 1024)
    assert '<option selected>9:16</option>' in app.PAGE and 'value="120"' in app.PAGE
    scenes = [app.Scene("", "", "1:35-2:00 ఆత్మ జ్ఞానం అంటే ఈ చక్రం ఆగడం. తాడు పాము కాదు."),
              app.Scene("", "", "అద్దంలో ప్రతిబింబం చూసి ఋతువులు మారినా చూసేవాడు ఒక్కడే.")]
    prompts = [app.build_shot_prompt(s, i + 1) for i, s in enumerate(scenes)]
    for pr in prompts:  # same character + world every shot
        assert "same lone Indian seeker" in pr and "glowing at the heart" in pr
        assert "deep indigo" in pr and "reflective dark water" in pr
    assert "golden wheel" in prompts[0]  # single dominant context action (.64)
    assert "witness figure watching seasons" in prompts[1]
    assert app.clean_narration("1:35-2:00 ఆత్మ జ్ఞానం") == "ఆత్మ జ్ఞానం"
    cues = app.subtitle_cues(scenes, [10, 10])
    assert all("1:35" not in c[2] for c in cues)
    # ~230 words needs ~2 min calm, not 60s squeezed
    assert app.natural_narration_seconds("మాట " * 230) > 110
    src = (ROOT / "video/app.py").read_text()
    assert "min(1.3" not in src and "tempo = min(1.0" in src  # never speed up
    assert "rate=SAY_RATE" in src and app.SAY_RATE <= 140
    assert "seed=1000 + i * 17" in src

def test_length_extends_instead_of_fast_narration(tmp_path, monkeypatch):
    script = tmp_path / "s.txt"
    script.write_text("ఆత్మ జ్ఞానం గురువు శిష్యుడికి నేర్పాడు. " * 30 + "\n", encoding="utf-8")
    class FakeModel:
        def __init__(self, model): pass
        def clip(self, prompt, dur, w, h, out, seed, log, progress=None,
                 scene_index=1, scene_total=1, percent_from=22, percent_to=90, preset="balanced"):
            assert h > w  # vertical by default
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                            f"testsrc2=s={w}x{h}:r=16:d=3.1", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(out)], check=True)
    def fake_narration(text, out, log):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "sine=frequency=440:sample_rate=44100", "-t", "5",
                        "-af", "volume=0.5", "-c:a", "pcm_s16le", str(out)], check=True)
        return out
    monkeypatch.setattr(app, "VideoModel", FakeModel)
    monkeypatch.setattr(app, "_ollama_plan", lambda shots, durs, log: None)
    monkeypatch.setattr(app, "narration_preflight", lambda log: True)
    monkeypatch.setattr(app, "synthesize_narration", fake_narration)
    logs = []
    r = app.make_video(script, tmp_path / "o.mp4", duration=30, log=logs.append,
                       heartbeat_seconds=10, checkpoint_root=tmp_path / "ckpt")
    assert r["requested_seconds"] == 30 and r["target_seconds"] > 60
    assert any("instead of speeding the voice up" in x for x in logs)
    assert abs(r["quality_check"]["duration"] - r["target_seconds"]) <= 1.5


def test_selectable_models_and_context():
    assert set(app.VIDEO_MODELS) == {"wan2.2-5b", "wan-1.3b", "wan-14b", "ltx", "cogvideox-5b"}
    assert app.resolve_model("wan-14b")[0].endswith("14B-Diffusers")
    assert app.resolve_model("ltx")[1]["pipeline"] == "LTXPipeline"
    assert 'id="model"' in app.PAGE and "wan-14b" in app.PAGE
    pr = app.build_shot_prompt(app.Scene("", "", "చక్రం ఆగడం, బంధం తెగడం, విముక్తి"), 1)
    assert "golden wheel" in pr  # one action only, no keyword soup (.64)
