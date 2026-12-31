"""Local Telugu text-to-speech options (no cloud by default).

Providers, in auto order:
  piper   - local neural TTS if `piper` + a Telugu voice (.onnx) are present
            (set PIPER_TELUGU_MODEL=/path/te_IN-....onnx or put it in ./voices/)
  say     - macOS built-in; Telugu voice "Lekha" if downloaded, else default
  windows - Windows SAPI via PowerShell; Telugu voice if installed
  espeak  - espeak-ng -v te (robotic but offline everywhere)
  edge    - Microsoft Edge online voices (te-IN-ShrutiNeural) - ONLINE, opt-in only
  none    - no narration; subtitles + music, exact target duration
"""
from __future__ import annotations
import os, platform, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _piper_model() -> Path | None:
    env = os.environ.get("PIPER_TELUGU_MODEL")
    if env and Path(env).exists():
        return Path(env)
    for d in [ROOT / "voices", Path.home() / ".local/share/piper-voices"]:
        if d.exists():
            hits = sorted(d.glob("te_*.onnx")) + sorted(d.glob("*telugu*.onnx"))
            if hits:
                return hits[0]
    return None


def available() -> dict[str, bool]:
    return {
        "piper": bool(shutil.which("piper") and _piper_model()),
        "say": platform.system() == "Darwin" and bool(shutil.which("say")),
        "windows": platform.system() == "Windows",
        "espeak": bool(shutil.which("espeak-ng") or shutil.which("espeak")),
        "edge": bool(shutil.which("edge-tts")),
        "none": True,
    }


def pick(requested: str) -> str:
    avail = available()
    if requested and requested != "auto":
        if avail.get(requested):
            return requested
        raise RuntimeError(
            f"Voice '{requested}' is not available on this computer. "
            f"Available: {', '.join(k for k, v in avail.items() if v)}. "
            "See README 'Telugu voice' for setup, or choose voice=none (subtitles + music).")
    for name in ("piper", "say", "windows", "espeak"):
        if avail.get(name):
            return name
    return "none"


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {(r.stderr or r.stdout)[-500:]}")
    return r


def synthesize(provider: str, text: str, out_wav: Path, rate: float = 1.0) -> Path:
    """rate >1 = faster. Returns wav/mp3 path."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if provider == "piper":
        model = _piper_model()
        length = max(0.6, min(1.6, 1.0 / rate))
        _run([shutil.which("piper"), "--model", str(model), "--length-scale", f"{length:.2f}",
              "--output_file", str(out_wav)], input=text)
    elif provider == "say":
        wpm = int(150 * rate)
        aiff = out_wav.with_suffix(".aiff")
        try:
            _run(["say", "-v", "Lekha", "-r", str(wpm), "-o", str(aiff), text])
        except RuntimeError:
            _run(["say", "-r", str(wpm), "-o", str(aiff), text])
        _to_wav(aiff, out_wav)
    elif provider == "windows":
        txt = out_wav.with_suffix(".txt")
        txt.write_text(text, encoding="utf-8")
        sapi_rate = max(-5, min(5, round((rate - 1.0) * 6)))
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'te-*' } | Select-Object -First 1; "
            "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
            f"$s.Rate = {sapi_rate}; "
            f"$s.SetOutputToWaveFile('{out_wav}'); "
            f"$s.Speak([IO.File]::ReadAllText('{txt}', [Text.Encoding]::UTF8)); $s.Dispose()"
        )
        _run(["powershell", "-NoProfile", "-Command", ps])
    elif provider == "espeak":
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        _run([exe, "-v", "te", "-s", str(int(145 * rate)), "-w", str(out_wav), text])
    elif provider == "edge":
        mp3 = out_wav.with_suffix(".mp3")
        pct = int((rate - 1.0) * 100)
        _run([shutil.which("edge-tts"), "--voice", "te-IN-ShrutiNeural",
              f"--rate={pct:+d}%", "--text", text, "--write-media", str(mp3)])
        _to_wav(mp3, out_wav)
    else:
        raise ValueError(provider)
    if not out_wav.exists() or out_wav.stat().st_size < 1000:
        raise RuntimeError(f"{provider} produced no audio")
    return out_wav


def _to_wav(src: Path, dst: Path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found - run the one-command launcher once to install it.")
    _run([ffmpeg, "-y", "-i", str(src), "-ar", "44100", "-ac", "1", str(dst)])
