import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_video.script_parse import parse_script, allocate_durations


def test_sample_docx():
    sample = Path(__file__).resolve().parents[1] / "sample" / "chinna-deepam.docx"
    script = parse_script(sample)
    assert script.title == "చిన్న దీపం"
    assert len(script.scenes) == 5
    assert script.scenes[2].lines[0].speaker == "అమ్మమ్మ"
    durs = allocate_durations(script.scenes, 60)
    assert abs(sum(durs) - (60 - 3 - 2.5)) < 0.01
    assert all(d >= 2.0 for d in durs)


def test_plain_text_autosplit(tmp_path=None):
    import tempfile, os
    text = "నా కథ\n\n" + " ".join(["ఇది ఒక తెలుగు వాక్యం."] * 40)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(text); path = f.name
    try:
        script = parse_script(path)
        assert len(script.scenes) >= 2
    finally:
        os.unlink(path)


if __name__ == "__main__":
    test_sample_docx(); test_plain_text_autosplit(); print("tests OK")


def test_real_motion_defaults_and_prompt():
    from telugu_video.pipeline import Options
    from telugu_video import ai_images, photo
    opts = Options()
    assert opts.visual == "real"  # photorealistic by default, not cartoon
    prompt = ai_images.build_prompt("సూర్యోదయం, ఆలయం, నది", "అమ్మమ్మ దీపం వెలిగించింది")
    assert "photorealistic" in prompt and "temple" in prompt
    assert "cartoon" in ai_images.NEGATIVE
    img = photo.render_backdrop(640, 360, "cinematic", 2, "రాత్రి దీపాలు", "")
    assert img.size == (640, 360)
    ov = photo.cinematic_overlay(640, 360, title="శీర్షిక", subtitle="ఉపశీర్షిక")
    assert ov.mode == "RGBA"
