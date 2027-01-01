import importlib.util, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_app62", ROOT / "video/app.py")
app = importlib.util.module_from_spec(spec); sys.modules["video_app62"] = app; spec.loader.exec_module(app)

def test_build_shots_no_loop_variety():
    from telugu_book import APP_BUILD
    assert APP_BUILD == "2027-01-01.67-video-resume-honesty" == app.BUILD
    scenes = [app.Scene("", "ఆలయం దీపం", "ఆత్మ జ్ఞానం గురువు శిష్యుడు ధ్యానం ప్రార్థన. " * 6),
              app.Scene("", "నది", "గంగా నది ఒడ్డున సూర్యోదయం పక్షులు పూలు. " * 6)]
    shots, durations = app.split_shots(scenes, 60, "balanced")
    assert len(shots) == 10 and abs(sum(durations) - 60) < 0.01
    assert max(durations) <= 6.5  # no 30s looped scene
    prompts = [app.build_shot_prompt(s, i + 1) for i, s in enumerate(shots)]
    assert len(set(prompts)) == len(prompts)  # every shot different prompt/framing
    src = (ROOT / "video/app.py").read_text()
    assert '"-stream_loop"' not in src and "volume=0.05" not in src
    assert "minterpolate" in app.render_filter(6, 3.06, 832, 480, 1)
    assert "reverse" in app.render_filter(5, 2.06, 832, 480, 2)  # ping-pong, not loop
    cues = app.subtitle_cues(shots, durations)
    assert len(cues) >= 10 and all(len(c[2]) <= 44 for c in cues)
    assert 'id="music"' in app.PAGE and "Telugu narration is always included" in app.PAGE
    shots_est, minutes = app.estimate_minutes(60, "balanced")
    assert shots_est == 10 and minutes > 0

def test_real_ffmpeg_narration_music_subtitles_qc(tmp_path, monkeypatch):
    script = tmp_path / "s.txt"
    script.write_text("ఆత్మ జ్ఞానం గురువు శిష్యుడికి ఆలయంలో దీపం వెలిగించి ధ్యానం నేర్పాడు. " * 4 +
                      "\n\nగంగా నది ఒడ్డున సూర్యోదయం పక్షులు పూలు అందంగా ఉన్నాయి. " * 4 + "\n",
                      encoding="utf-8")
    calls = []
    class FakeModel:
        def __init__(self, model): pass
        def clip(self, prompt, dur, w, h, out, seed, log, progress=None,
                 scene_index=1, scene_total=1, percent_from=22, percent_to=90, preset="balanced"):
            calls.append((scene_index, seed, prompt))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                            f"testsrc2=s={w}x{h}:r=16:d=3.1", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(out)], check=True)
    def fake_narration(text, out, log):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "sine=frequency=440:sample_rate=44100", "-t", "5",
                        "-af", "volume=0.5", "-c:a", "pcm_s16le", str(out)], check=True)
        return out
    monkeypatch.setattr(app, "VideoModel", FakeModel)
    monkeypatch.setattr(app, "narration_preflight", lambda log: True)
    monkeypatch.setattr(app, "synthesize_narration", fake_narration)
    logs = []
    r = app.make_video(script, tmp_path / "o.mp4", duration=24, log=logs.append,
                       heartbeat_seconds=10, checkpoint_root=tmp_path / "ckpt")
    assert len(calls) >= 4 and len({c[1] for c in calls}) == 1  # .63: same seed, consistent character
    assert r["shots"] == len(calls) and r["narration"] and r["music"] and r["subtitle_cues"] >= 4
    assert r["quality_check"]["mean_db"] > -35  # audible narration + music
    assert r["quality_check"]["subtitle_diff"] > 2  # subtitles actually burned
    assert r["target_seconds"] > 24  # .63: extended for calm narration, not sped up
    assert abs(r["quality_check"]["duration"] - r["target_seconds"]) <= 1.5
    assert any("Quality check PASSED" in x for x in logs)
    assert any("background music ON" in x for x in logs)
