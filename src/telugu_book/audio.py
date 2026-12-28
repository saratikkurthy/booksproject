"""Local-only audio narration (text-to-speech). Never cloud.

Two local engines are supported, in this auto-preference order:

1. macOS ``say`` — only when ``say -v ?`` lists a Telugu voice
   (locale ``te_*`` / a voice name mentioning Telugu). ``say`` with only
   e.g. English voices is reported *unavailable* for Telugu: an English
   voice reading Telugu script produces gibberish, so it is never used
   as a silent fallback. Whether a Telugu voice exists depends on the
   macOS version and on voices downloaded in System Settings >
   Accessibility > Spoken Content; this module detects, never assumes.
2. Piper (https://github.com/rhasspy/piper) — a local binary plus a
   local Telugu ``.onnx`` voice model. Binary from
   ``TELUGU_BOOK_PIPER_BIN`` / ``PIPER_BIN`` / PATH / common install
   dirs; model from the ``piper_model`` argument,
   ``TELUGU_BOOK_PIPER_MODEL`` / ``PIPER_MODEL``, or a ``te*.onnx`` /
   ``*telugu*.onnx`` file under ``TELUGU_BOOK_PIPER_MODEL_DIR``,
   ``~/.local/share/piper`` or ``~/Library/Application Support/piper``.

API
---
    tts_status(engine="auto", *, voice=None, piper_model=None,
               environ=None) -> dict
        {"available": bool, "engine": "say"|"piper"|None,
         "detail": str, "setup_hint": str, "voice": str|None,
         "piper_binary": str|None, "piper_model": str|None,
         "say_binary": str|None, "engines": {...per-engine detail...}}

    build_chapter_text(chapter, verses, source_language="sanskrit")
        Plain Telugu narration text: chapter heading, then per verse
        tatparyam + vivaranam (summary) + bhavam, or the prose Telugu
        translation. Pratipadartha word lists, notes, markup and
        unreadable/failed placeholders are excluded.

    synthesize_chapter(text, output_path, engine="auto", *, force=False,
                       timeout=1800, voice=None, piper_model=None,
                       rate=None, environ=None) -> Path
        Checkpoint-friendly: an existing non-empty output is returned
        untouched unless force=True. Text goes to the engine on stdin
        (never through a shell). ``say`` writes .aiff (or .wav via
        --data-format); piper writes .wav. Other suffixes (e.g. .mp3)
        raise ValueError rather than silently changing the path; a
        suffix-less path gains the engine's suffix and the actual path
        is returned. Output is written to a temp file in the same
        directory and renamed on success, so a failed/timed-out run
        never leaves a partial file that looks like a checkpoint.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from .docx_book import chapter_label, telugu_number
from .models import UNREADABLE, Chapter, Verse
from .prose_text import is_tiny_noncontent

ENGINES = ("auto", "say", "piper")
DEFAULT_TIMEOUT = 1800  # a long chapter at local TTS speed; caller-tunable

_PIPER_BIN_ENVS = ("TELUGU_BOOK_PIPER_BIN", "PIPER_BIN", "PIPER_BINARY")
_PIPER_MODEL_ENVS = ("TELUGU_BOOK_PIPER_MODEL", "PIPER_MODEL",
                     "TELUGU_BOOK_TTS_MODEL")
_PIPER_MODEL_DIR_ENVS = ("TELUGU_BOOK_PIPER_MODEL_DIR", "PIPER_MODEL_DIR")
_PIPER_BIN_DIRS = ("~/.local/bin/piper", "/opt/homebrew/bin/piper",
                   "/usr/local/bin/piper", "~/AppData/Local/piper/piper.exe",
                   "C:/Program Files/piper/piper.exe")
_PIPER_MODEL_DIRS = ("~/.local/share/piper",
                     "~/Library/Application Support/piper",
                     "~/.local/share/piper-voices",
                     "~/AppData/Local/piper", "~/AppData/Roaming/piper")

_SETUP_HINT = (
    "Local Telugu narration needs one of: (1) macOS `say` with a Telugu "
    "voice — check System Settings > Accessibility > Spoken Content > "
    "System Voice and download a Telugu voice if your macOS offers one "
    "(not every macOS version does); or (2) Piper installed locally "
    "with a Telugu (te_IN) .onnx voice model, pointed to by the "
    "TELUGU_BOOK_PIPER_MODEL environment variable (binary via "
    "TELUGU_BOOK_PIPER_BIN if it is not on PATH). No cloud TTS is used."
)


class TTSError(RuntimeError):
    """Local TTS unavailable or synthesis failed (message is user-facing)."""


# --------------------------------------------------------------------------
# Narration text
# --------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_MARKDOWN_RE = re.compile(r"(\*\*|__|^#{1,6}\s+|^>\s+)", re.MULTILINE)
_PLACEHOLDER_RE = re.compile(
    r"\[[^\]]*(?:not readable|generation failed|translation failed|"
    r"చదవలేకపోయాము|తయారుకాలేదు)[^\]]*\]", re.IGNORECASE)


def clean_narration_text(text: str) -> str:
    """Strip markup/placeholders so the voice reads plain Telugu prose."""
    cleaned = _TAG_RE.sub(" ", str(text or ""))
    cleaned = _PLACEHOLDER_RE.sub(" ", cleaned)
    cleaned = cleaned.replace(UNREADABLE, " ")
    cleaned = _MARKDOWN_RE.sub("", cleaned)
    cleaned = cleaned.replace("*", " ").replace("`", " ")
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _verse_narration(verse: Verse, prose: bool) -> str:
    if verse.is_unreadable:
        return ""
    if prose:
        if is_tiny_noncontent(verse.source_text or verse.devanagari):
            return ""
        return clean_narration_text(verse.translation or verse.telugu)
    fields = [verse.tatparyam, verse.summary, verse.bhavam]
    text = "\n".join(clean_narration_text(f) for f in fields if f and f.strip())
    if not text.strip() and verse.status != "failed":
        # Nothing generated yet: the Telugu-lipi verse itself is at least
        # readable by a Telugu voice (Devanagari original is not).
        text = clean_narration_text(verse.telugu)
    return text.strip()


def build_chapter_text(chapter, verses=None, source_language="sanskrit",
                       include_heading=True, include_verse_numbers=True,
                       prose=None) -> str:
    """Plain Telugu narration text for one chapter (see module docstring).

    Accepts ``build_chapter_text(chapter, verses)`` (verses filtered to
    the chapter) or ``build_chapter_text(verses)``.
    """
    if verses is None and isinstance(chapter, (list, tuple)):
        chapter, verses = None, list(chapter)
    verse_list = [v if isinstance(v, Verse) else Verse.from_dict(v)
                  if isinstance(v, dict) else v for v in (verses or [])]
    if prose is None:
        prose = source_language in {"hindi", "english"} or any(
            getattr(v, "kind", "") == "paragraph" for v in verse_list)
    parts: list[str] = []
    if chapter is not None:
        if isinstance(chapter, dict):
            chapter = Chapter.from_dict(chapter)
        verse_list = [v for v in verse_list if v.chapter_index == chapter.index]
        if include_heading:
            heading = clean_narration_text(
                chapter_label(chapter, verse_list, source_language,
                              prose=prose))
            # Drop the "(N శ్లోకాలు)" count: fine in a TOC, noise aloud.
            heading = re.sub(r"\s*\([^)]*\)\s*$", "", heading).strip()
            if heading:
                parts.append(heading + ".")
    for verse in verse_list:
        text = _verse_narration(verse, prose)
        if not text:
            continue
        if include_verse_numbers and not prose and chapter is not None:
            parts.append(f"శ్లోకం {telugu_number(chapter.index)}."
                         f"{telugu_number(verse.number)}.")
        parts.append(text)
    return "\n\n".join(parts).strip()


# Aliases for coordinator convenience.
chapter_narration_text = build_chapter_text
narration_text_for_chapter = build_chapter_text


# --------------------------------------------------------------------------
# Engine detection
# --------------------------------------------------------------------------

_VOICE_LINE_RE = re.compile(
    r"^(?P<name>.+?)\s{2,}(?P<locale>[a-z]{2,3}(?:[_-][A-Za-z]{2,4})?)\b")


def parse_say_voices(output: str) -> list[dict]:
    """Parse ``say -v ?`` output into [{"name":..., "locale":...}, ...]."""
    voices = []
    for line in str(output or "").splitlines():
        match = _VOICE_LINE_RE.match(line.rstrip())
        if match:
            voices.append({"name": match.group("name").strip(),
                           "locale": match.group("locale")})
    return voices


def _is_telugu_voice(voice: dict) -> bool:
    locale = (voice.get("locale") or "").lower().replace("-", "_")
    return locale == "te" or locale.startswith("te_") \
        or "telugu" in (voice.get("name") or "").lower()


def _env(environ, names) -> str:
    for name in names:
        value = (environ.get(name) or "").strip()
        if value:
            return value
    return ""


def _find_say(environ) -> tuple[str | None, list[dict], str]:
    """Return (binary, telugu_voices, detail)."""
    binary = shutil.which("say") or (
        "/usr/bin/say" if Path("/usr/bin/say").exists() else None)
    if not binary:
        return None, [], "macOS `say` not found (not a Mac, or not on PATH)"
    try:
        result = subprocess.run([binary, "-v", "?"], capture_output=True,
                                text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return binary, [], f"`say -v ?` failed: {exc}"
    if result.returncode != 0:
        return binary, [], (f"`say -v ?` exited {result.returncode}: "
                            f"{(result.stderr or '').strip()[:200]}")
    voices = parse_say_voices(result.stdout)
    telugu = [v for v in voices if _is_telugu_voice(v)]
    if telugu:
        detail = ("Telugu voice(s) available: "
                  + ", ".join(v["name"] for v in telugu))
    else:
        detail = (f"`say` found but no Telugu voice among {len(voices)} "
                  "installed voice(s); an other-language voice will not "
                  "be used to read Telugu")
    return binary, telugu, detail


def _find_piper(environ, piper_model=None) -> tuple[str | None, str | None, str]:
    """Return (binary, model_path, detail)."""
    configured_bin = _env(environ, _PIPER_BIN_ENVS)
    binary = None
    if configured_bin:
        binary = shutil.which(configured_bin) or (
            configured_bin if Path(configured_bin).expanduser().exists() else None)
    if not binary:
        binary = shutil.which("piper")
    if not binary:
        for candidate in _PIPER_BIN_DIRS:
            path = Path(candidate).expanduser()
            if path.exists():
                binary = str(path)
                break
    model = str(piper_model or _env(environ, _PIPER_MODEL_ENVS) or "").strip()
    if model and not Path(model).expanduser().is_file():
        return binary, None, f"Piper model not found: {model}"
    if not model:
        search_dirs = [d for d in (_env(environ, _PIPER_MODEL_DIR_ENVS),) if d]
        search_dirs += list(_PIPER_MODEL_DIRS)
        for directory in search_dirs:
            base = Path(directory).expanduser()
            if not base.is_dir():
                continue
            for pattern in ("te*.onnx", "*telugu*.onnx", "*_te_*.onnx"):
                matches = sorted(base.rglob(pattern))
                if matches:
                    model = str(matches[0])
                    break
            if model:
                break
    if binary and model:
        return binary, str(Path(model).expanduser()), \
            f"Piper binary {binary} with model {model}"
    if binary and not model:
        return binary, None, ("Piper binary found but no Telugu .onnx model "
                              "(set TELUGU_BOOK_PIPER_MODEL)")
    if model and not binary:
        return None, str(Path(model).expanduser()), \
            "Piper model configured but piper binary not found"
    return None, None, "Piper binary/model not found"


def tts_status(engine="auto", *, voice=None, piper_model=None,
               environ=None) -> dict:
    """Report local Telugu TTS availability. See module docstring.

    ``engine`` is a preference: "auto" (say-with-Telugu-voice first,
    then piper), "say" or "piper". A specific preference that is
    unavailable reports available=False even if the other engine works.
    """
    preference = str(engine or "auto").strip().lower()
    if preference not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    environ = os.environ if environ is None else environ

    say_binary, telugu_voices, say_detail = _find_say(environ)
    chosen_voice = None
    if voice:
        match = next((v for v in telugu_voices if v["name"] == voice), None)
        if match:
            chosen_voice = match["name"]
        else:
            say_detail = (f"requested voice {voice!r} is not an installed "
                          f"Telugu voice ({say_detail})")
    elif telugu_voices:
        chosen_voice = telugu_voices[0]["name"]
    say_available = bool(say_binary and chosen_voice)

    piper_binary, model_path, piper_detail = _find_piper(environ, piper_model)
    piper_available = bool(piper_binary and model_path)

    engines = {
        "say": {"available": say_available, "binary": say_binary,
                "voice": chosen_voice,
                "telugu_voices": [v["name"] for v in telugu_voices],
                "detail": say_detail},
        "piper": {"available": piper_available, "binary": piper_binary,
                  "model": model_path, "detail": piper_detail},
    }
    if preference == "say":
        selected = "say" if say_available else None
    elif preference == "piper":
        selected = "piper" if piper_available else None
    else:
        selected = "say" if say_available else "piper" if piper_available else None

    if selected == "say":
        detail = f"macOS say, Telugu voice {chosen_voice!r}"
    elif selected == "piper":
        detail = piper_detail
    elif preference == "say":
        detail = say_detail
    elif preference == "piper":
        detail = piper_detail
    else:
        detail = f"No local Telugu TTS: {say_detail}; {piper_detail}"
    return {
        "available": selected is not None,
        "engine": selected,
        "detail": detail,
        "setup_hint": "" if selected else _SETUP_HINT,
        "voice": chosen_voice if selected == "say" else None,
        "say_binary": say_binary,
        "piper_binary": piper_binary,
        "piper_model": model_path,
        "engines": engines,
    }


# --------------------------------------------------------------------------
# Synthesis
# --------------------------------------------------------------------------

def build_tts_command(engine: str, output_path, *, binary: str,
                      voice: str | None = None, piper_model: str | None = None,
                      rate: int | None = None) -> list[str]:
    """Argv for one engine reading narration text from stdin (no shell)."""
    output = str(output_path)
    if engine == "say":
        command = [binary]
        if voice:
            command += ["-v", voice]
        if rate:
            command += ["-r", str(int(rate))]
        if Path(output).suffix.lower() == ".wav":
            # LEI16 PCM in a .wav container; plain `say -o x.wav` would
            # otherwise write AIFF data under a .wav name on some macOS.
            command += ["--data-format=LEI16@22050"]
        command += ["-o", output, "-f", "-"]  # -f - : read text from stdin
        return command
    if engine == "piper":
        if not piper_model:
            raise TTSError("Piper synthesis needs a Telugu .onnx model "
                           "(set TELUGU_BOOK_PIPER_MODEL)")
        return [binary, "--model", str(piper_model),
                "--output_file", output]
    raise ValueError(f"unknown TTS engine {engine!r}")


def synthesize_chapter(text, output_path, engine="auto", *, force=False,
                       timeout=DEFAULT_TIMEOUT, voice=None, piper_model=None,
                       rate=None, environ=None) -> Path:
    """Synthesize narration ``text`` to ``output_path`` locally.

    See module docstring for suffix, checkpoint and failure semantics.
    Raises TTSError when no suitable local engine is available or the
    engine fails/times out; ValueError for empty text or an output
    suffix the selected engine cannot write.
    """
    output_path = Path(output_path)
    if not force and output_path.is_file() and output_path.stat().st_size > 0:
        return output_path  # checkpoint: already narrated
    narration = clean_narration_text(text)
    if not narration:
        raise ValueError("no narration text to synthesize")

    status = tts_status(engine, voice=voice, piper_model=piper_model,
                        environ=environ)
    if not status["available"]:
        raise TTSError(f"{status['detail']}. {status['setup_hint']}".strip())
    selected = status["engine"]

    suffix = output_path.suffix.lower()
    if selected == "say":
        if not suffix:
            output_path = output_path.with_suffix(".aiff")
            suffix = ".aiff"
        if suffix not in {".aiff", ".aif", ".wav"}:
            raise ValueError(
                f"macOS say cannot write {suffix} directly; use .aiff or .wav")
        binary = status["say_binary"]
    else:
        if not suffix:
            output_path = output_path.with_suffix(".wav")
            suffix = ".wav"
        if suffix != ".wav":
            raise ValueError(f"Piper writes .wav only, not {suffix}")
        binary = status["piper_binary"]

    # Re-check after suffix resolution (suffix-less checkpoint path).
    if not force and output_path.is_file() and output_path.stat().st_size > 0:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Temp file keeps the real suffix: `say` infers the container from it.
    temp_path = output_path.with_name(
        f".{output_path.stem}.tmp{output_path.suffix}")
    command = build_tts_command(
        selected, temp_path, binary=binary, voice=status["voice"],
        piper_model=status["piper_model"], rate=rate)
    try:
        result = subprocess.run(command, input=narration, text=True,
                                capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        temp_path.unlink(missing_ok=True)
        raise TTSError(
            f"{selected} narration timed out after {timeout}s") from exc
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise TTSError(f"could not run {selected}: {exc}") from exc
    if result.returncode != 0 or not temp_path.is_file() \
            or temp_path.stat().st_size == 0:
        temp_path.unlink(missing_ok=True)
        stderr = (result.stderr or "").strip()[-500:]
        raise TTSError(
            f"{selected} narration failed (exit {result.returncode})"
            + (f": {stderr}" if stderr else ""))
    os.replace(temp_path, output_path)
    return output_path


# Alias: the function synthesizes any narration text, chapter or not.
synthesize_text = synthesize_chapter

__all__ = [
    "TTSError", "tts_status", "build_chapter_text", "chapter_narration_text",
    "narration_text_for_chapter", "clean_narration_text",
    "synthesize_chapter", "synthesize_text", "build_tts_command",
    "parse_say_voices", "ENGINES", "DEFAULT_TIMEOUT",
]
