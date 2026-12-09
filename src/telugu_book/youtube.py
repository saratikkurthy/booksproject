"""YouTube video/playlist -> local transcript -> Telugu prose book.

Privacy/locality contract: the only outbound network use in this module
is fetching the exact YouTube URL the user pasted (metadata, audio or
captions, through yt-dlp) and the first-use download of a local Whisper
transcription model by its own library. Transcription itself is local:
mlx-whisper on Apple Silicon when installed, otherwise faster-whisper,
otherwise openai-whisper. No cloud transcription/translation service is
ever contacted.

Sarat asked for content *from the audio*, so audio transcription is the
default. Existing captions are used only when the Advanced
"use captions if available" option is explicitly switched on; if no
suitable captions exist that option falls back to audio transcription
and says so in the log.

Checkpoint layout under the job checkpoint root::

    youtube/source.json                  playlist/video metadata index
    youtube/<video-id>/metadata.json
    youtube/<video-id>/audio.<ext>       downloaded audio (reused)
    youtube/<video-id>/audio.json        completed-audio marker
    youtube/<video-id>/chunks/           10-minute WAV chunks
    youtube/<video-id>/transcript-chunk-NNNN.json
    youtube/<video-id>/captions.*        caption fast-path file
    youtube/<video-id>/transcript.json   combined transcript

Resume therefore reuses the download, every finished transcription
chunk and (in the pipeline) every finished paragraph translation.
"""
from __future__ import annotations

import html
import inspect
import importlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .checkpoint import atomic_write_json, fingerprint, sha256_file
from .models import UNREADABLE, Chapter, Verse
from .prose_text import (
    clean_transcript_text, dominant_script, garbled_transcript_issue,
    has_repetition_loop, is_tiny_noncontent, script_counts,
    trim_repetition)

YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com",
    "music.youtube.com", "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
YOUTUBE_SHORT_HOSTS = {"youtu.be", "www.youtu.be"}
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_PLAYLIST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,64}$")

# First-use download sizes are approximate and shown in the Web UI so a
# large model is never downloaded by surprise.
TRANSCRIPTION_MODELS = {
    "tiny": {"label": "Tiny — fastest, lowest accuracy · ~75 MB first download",
             "size_mb": 75},
    "base": {"label": "Base — fast, basic accuracy · ~145 MB first download",
             "size_mb": 145},
    "small": {"label": "Small — balanced speed/accuracy · ~465 MB first download",
              "size_mb": 465},
    "medium": {"label": "Medium — slower, better accuracy · ~1.5 GB first download",
               "size_mb": 1500},
    "large-v3-turbo": {
        "label": "Large v3 Turbo — faster, good for clear speech · ~1.6 GB first download",
        "size_mb": 1600},
    "large-v3": {
        "label": "Large v3 — recommended for Telugu/Indic, singing & music (slower, best accuracy) · ~3.1 GB first download",
        "size_mb": 3100},
}
TRANSCRIPTION_ENGINES = ("auto", "mlx-whisper", "faster-whisper",
                         "openai-whisper")
_ENGINE_MODULES = {
    "mlx-whisper": "mlx_whisper",
    "faster-whisper": "faster_whisper",
    "openai-whisper": "whisper",
}
LANGUAGE_CODES = {
    "english": "en", "hindi": "hi", "telugu": "te", "sanskrit": "sa",
}
CODE_TO_LANGUAGE = {v: k for k, v in LANGUAGE_CODES.items()}
CODE_TO_LANGUAGE.update({
    "ta": "tamil", "kn": "kannada", "ml": "malayalam",
    "mr": "marathi", "bn": "bengali", "ur": "urdu",
    "gu": "gujarati", "pa": "punjabi", "or": "odia",
    "as": "assamese", "ne": "nepali",
})
LANGUAGE_CODES.update({v: k for k, v in CODE_TO_LANGUAGE.items()})

SETUP_GUIDANCE = (
    "One-time YouTube setup is missing on this Mac. Open Settings & "
    "Access → Setup status and click Install YouTube tools (on this "
    "Mac only). That installs yt-dlp and local Whisper into the "
    "Telugu Book environment and ffmpeg through Homebrew when "
    "available — no command prompt. When it succeeds, go to My Books "
    "and Resume the same YouTube job; do not recreate it."
)

CHUNK_SECONDS = 600  # 10-minute transcription chunks


class YouTubeError(ValueError):
    """Plain, user-facing YouTube problem with a next step."""


class YouTubeCancelled(RuntimeError):
    """Cooperative stop during fetch/transcription."""


@dataclass(frozen=True)
class YouTubeRef:
    kind: str  # video | playlist
    video_id: str = ""
    playlist_id: str = ""
    canonical_url: str = ""
    original_url: str = ""


def parse_youtube_url(url: str) -> YouTubeRef:
    """Validate a pasted YouTube URL and extract its video/playlist id.

    Accepts watch, youtu.be, shorts, live, embed and playlist links.
    A watch link that also carries a playlist id is treated as the
    single video the user pasted, not the whole playlist. Non-YouTube,
    private/local and credential-bearing URLs are rejected.
    """
    text = (url or "").strip()
    if not text:
        raise YouTubeError("Paste a YouTube video or playlist URL first.")
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"}:
        raise YouTubeError(
            "That is not a YouTube link. Paste a full https:// YouTube "
            "video or playlist URL.")
    if parsed.username or parsed.password:
        raise YouTubeError(
            "That YouTube link contains a username/password and was "
            "rejected. Paste the plain public YouTube URL.")
    host = (parsed.hostname or "").lower().rstrip(".")
    query = parse_qs(parsed.query)
    playlist_id = (query.get("list") or [""])[0].strip()
    if playlist_id and not _PLAYLIST_ID_RE.fullmatch(playlist_id):
        playlist_id = ""

    def video_ref(video_id: str) -> YouTubeRef:
        if not _VIDEO_ID_RE.fullmatch(video_id or ""):
            raise YouTubeError(
                "That YouTube link does not contain a valid video id. "
                "Open the video on YouTube and copy its Share/watch link.")
        return YouTubeRef(
            kind="video", video_id=video_id, playlist_id=playlist_id,
            canonical_url=f"https://www.youtube.com/watch?v={video_id}",
            original_url=text)

    if host in YOUTUBE_SHORT_HOSTS:
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) != 1:
            raise YouTubeError(
                "That youtu.be link does not contain a valid video id.")
        return video_ref(parts[0])
    if host not in YOUTUBE_HOSTS:
        raise YouTubeError(
            "That is not a YouTube link (only youtube.com / youtu.be "
            "links are accepted here). For a webpage use the Webpage "
            "source; for a PDF use PDF file/PDF link.")
    parts = [p for p in parsed.path.split("/") if p]
    if parts == ["watch"]:
        video_id = (query.get("v") or [""])[0].strip()
        if video_id:
            return video_ref(video_id)
        if playlist_id:
            return YouTubeRef(
                kind="playlist", playlist_id=playlist_id,
                canonical_url=(
                    "https://www.youtube.com/playlist?list="
                    f"{playlist_id}"),
                original_url=text)
        raise YouTubeError(
            "That YouTube watch link has no video id. Copy the full "
            "link from the video page.")
    if len(parts) == 2 and parts[0] in {"shorts", "live", "embed", "v"}:
        return video_ref(parts[1])
    if parts == ["playlist"]:
        if not playlist_id:
            raise YouTubeError(
                "That YouTube playlist link has no playlist id. Copy "
                "the full playlist link.")
        return YouTubeRef(
            kind="playlist", playlist_id=playlist_id,
            canonical_url=(
                f"https://www.youtube.com/playlist?list={playlist_id}"),
            original_url=text)
    raise YouTubeError(
        "That YouTube link type is not supported. Paste a video "
        "(watch/shorts/live/embed), youtu.be or playlist link.")


def format_timestamp(seconds: float | int | None) -> str:
    total = max(0, int(round(float(seconds or 0))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_duration(seconds: float | int | None) -> str:
    if not seconds:
        return "unknown duration"
    return format_timestamp(seconds)


def find_tool(name: str, which=shutil.which) -> str | None:
    """Find a tool on PATH or in fixed Mac/app locations.

    The Web UI may have been launched from Finder before Homebrew
    installed ffmpeg, so its PATH may not yet include
    ``/opt/homebrew/bin``.  Checking fixed locations lets the running
    server verify/use newly installed tools and Resume a failed
    YouTube job without recreating it.  Injected ``which`` callables
    are honoured first (tests).
    """
    found = which(name)
    if found:
        return found
    candidates: list[Path] = []
    try:
        candidates.append(Path(sys.executable).resolve().parent / name)
    except Exception:
        pass
    candidates.extend([
        Path("/opt/homebrew/bin") / name,
        Path("/usr/local/bin") / name,
        Path.home() / ".local" / "bin" / name,
    ])
    for candidate in candidates:
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        except OSError:
            continue
    return None


def youtube_setup_status(which=shutil.which, find_spec=None,
                         system: str | None = None,
                         machine: str | None = None) -> dict:
    """Detect yt-dlp, ffmpeg and the local transcription engine."""
    # Packages installed by the one-click setup into this running
    # server's .venv must become visible without recreating jobs.
    importlib.invalidate_caches()
    find_spec = find_spec or importlib.util.find_spec
    system = system or platform.system()
    machine = machine or platform.machine()
    # Default detection also checks fixed install locations; injected
    # test doubles keep their exact behaviour.
    lookup = (lambda name: find_tool(name, shutil.which)) \
        if which is shutil.which else which
    yt_dlp_binary = lookup("yt-dlp")
    yt_dlp_module = find_spec("yt_dlp") is not None
    ffmpeg = lookup("ffmpeg")
    engines = []
    for engine, module in _ENGINE_MODULES.items():
        if find_spec(module) is not None:
            engines.append(engine)
    # mlx-whisper is Apple-Silicon only; prefer it there, then the
    # portable faster-whisper, then openai-whisper.
    selected = ""
    if "mlx-whisper" in engines and system == "Darwin" and machine in {
            "arm64", "aarch64"}:
        selected = "mlx-whisper"
    elif "faster-whisper" in engines:
        selected = "faster-whisper"
    elif "openai-whisper" in engines:
        selected = "openai-whisper"
    elif engines:
        selected = engines[0]
    return {
        "yt_dlp": bool(yt_dlp_binary or yt_dlp_module),
        "yt_dlp_detail": yt_dlp_binary or (
            "Python module yt_dlp" if yt_dlp_module else "not found"),
        "ffmpeg": bool(ffmpeg),
        "ffmpeg_detail": ffmpeg or "not found",
        "engines": engines,
        "engine": selected,
        "audio_ready": bool((yt_dlp_binary or yt_dlp_module)
                            and ffmpeg and selected),
        "captions_ready": bool(yt_dlp_binary or yt_dlp_module),
        "setup_hint": SETUP_GUIDANCE,
        "apple_silicon": system == "Darwin" and machine in {
            "arm64", "aarch64"},
    }


def plain_youtube_error(message: str) -> str:
    """Map a yt-dlp/engine error to a plain message with a next step."""
    text = str(message or "").strip()
    low = text.lower()
    if "private video" in low or "this video is private" in low:
        return ("This YouTube video is private, so its audio cannot be "
                "fetched. Use a public/unlisted video you have the "
                "right to use, or ask the owner to make it accessible.")
    if "age" in low and ("restrict" in low or "confirm" in low
                         or "sign in" in low):
        return ("This YouTube video is age-restricted and needs a "
                "signed-in account, which this local tool does not use. "
                "Choose another video or a public copy.")
    if "members-only" in low or "members only" in low or "join this channel" in low:
        return ("This is a members-only YouTube video and cannot be "
                "fetched without channel membership. Choose a public video.")
    if "video unavailable" in low or "removed" in low or "deleted" in low:
        return ("This YouTube video is unavailable (removed, deleted or "
                "blocked in this region). Check the link in a browser "
                "and choose an available video.")
    if "copyright" in low or "blocked" in low and "country" in low:
        return ("This YouTube video is blocked (copyright/region) and "
                "its audio cannot be fetched here. Choose another video.")
    if "live" in low and ("not started" in low or "upcoming" in low
                          or "premiere" in low):
        return ("This YouTube live stream/premiere has not finished "
                "yet. Wait until it ends, then paste the link again.")
    if "no audio" in low or "no suitable format" in low or \
            "requested format is not available" in low:
        return ("No downloadable audio track was found for this video. "
                "It may be a silent/live video; choose another video, "
                "or try the Advanced captions option if captions exist.")
    if "sign in to confirm" in low or "bot" in low or "429" in low:
        return ("YouTube is temporarily refusing the fetch (bot/rate "
                "check). Wait a while and Resume; finished work is kept. "
                "Updating yt-dlp in the one-time setup may also help.")
    if "ffmpeg" in low and ("not found" in low or "no such" in low):
        return ("ffmpeg is missing, so YouTube audio cannot be split/"
                "decoded locally. " + SETUP_GUIDANCE)
    if "yt-dlp" in low and ("not found" in low or "no module" in low):
        return "yt-dlp is missing, so YouTube audio cannot be fetched. " \
            + SETUP_GUIDANCE
    if text:
        return (f"YouTube fetch/transcription failed: {text[:500]} "
                "Check the link in a browser, then Resume; finished "
                "work is kept.")
    return ("YouTube fetch/transcription failed for an unknown reason. "
            "Check the link in a browser, then Resume.")


def _clean_segment_text(text: str) -> str:
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    # Strip U+FFFD/control chars and Cyrillic/Greek/etc. gibberish
    # tokens Whisper sprinkles into Indic transcripts.
    return clean_transcript_text(text)


_CHROME_PHRASES = (
    "skip navigation", "avatar image", "create", "sign in", "subscribe",
    "youtube", "watch later", "share", "save", "like", "dislike",
)


def clean_youtube_title(title: str, fallback: str = "") -> str:
    """Strip YouTube page chrome accidentally captured as a title.

    e.g. 'Skip navigation Create 1 Avatar image Kalika Ashtakam'
    -> 'Kalika Ashtakam'.  A clean metadata title passes unchanged.
    """
    text = _clean_segment_text(title or "")
    if not text:
        return _clean_segment_text(fallback or "")
    low = text.lower()
    if "skip navigation" in low or "avatar image" in low:
        for phrase in ("skip navigation", "avatar image"):
            pos = low.rfind(phrase)
            if pos >= 0:
                text = text[pos + len(phrase):].strip(" -|·:0123456789")
                low = text.lower()
        # Drop leading chrome words/numbers left behind.
        words = text.split()
        while words and (words[0].lower().strip(".,:") in _CHROME_PHRASES
                         or words[0].isdigit()):
            words.pop(0)
        text = " ".join(words).strip()
    text = re.sub(r"\s*-\s*YouTube\s*$", "", text, flags=re.I).strip()
    return text or _clean_segment_text(fallback or "") or "YouTube video"


_HINT_LANGUAGES = ("telugu", "tamil", "hindi", "kannada", "malayalam",
                   "marathi", "bengali", "sanskrit", "english")


def _explicit_language_mention(text: str) -> str:
    """Language explicitly named as the content language, or "".

    'In Telugu With Lyrics And Meaning' -> 'telugu'.  A bare mention
    ('Telugu' anywhere in a title) also counts for titles, which are
    short and deliberate; callers pass description text separately.
    """
    low = f" {(text or '').lower()} "
    for language in _HINT_LANGUAGES:
        if f"in {language}" in low or f"{language} lyrics" in low \
                or f"{language} meaning" in low \
                or f"language: {language}" in low \
                or f"language {language}" in low:
            return language
    return ""


def metadata_language_hint(metadata: dict) -> str:
    """Spoken-language hint from title/description/channel/metadata.

    'Kalika Ashtakam In Telugu With Lyrics And Meaning' -> 'telugu',
    so Whisper is not left to mis-detect a Telugu bhajan as Tamil.

    Precedence matters on Resume: a stored metadata checkpoint can
    carry yt-dlp's ``language: ta`` for a Telugu video.  An explicit
    title mention therefore beats the stored metadata language code;
    the code is only a fallback when the title says nothing.
    """
    meta = metadata or {}
    title = str(meta.get("title") or "")
    hint = _explicit_language_mention(title)
    if hint:
        return hint
    low_title = title.lower()
    for language in _HINT_LANGUAGES:
        if re.search(rf"\b{language}\b", low_title):
            return language
    text = " ".join(str(meta.get(k) or "") for k in
                    ("title", "description", "channel"))
    name, ratio = dominant_script(text)
    if ratio >= 0.5 and name in CODE_TO_LANGUAGE.values():
        return name
    if name == "devanagari" and ratio >= 0.5:
        return "hindi"
    hint = _explicit_language_mention(
        str(meta.get("description") or ""))
    if hint:
        return hint
    code = str(meta.get("language") or "").split("-")[0].lower()
    if code in CODE_TO_LANGUAGE:
        return CODE_TO_LANGUAGE[code]
    return ""


# Short language/script lead-ins for Whisper's initial_prompt, in the
# target language itself so decoding is biased to that script.  Only
# the video's own title/channel keywords are appended -- no invented
# content, lyrics or facts.
_PROMPT_LEAD = {
    "te": "ఇది తెలుగు భాషలో మాట్లాడే వీడియో. తెలుగు లిపిలోనే రాయండి.",
    "hi": "यह हिंदी भाषा का वीडियो है। देवनागरी लिपि में लिखें।",
    "sa": "इदं संस्कृतभाषायाः चलचित्रम्। देवनागरीलिप्यां लिखत।",
    "ta": "இது தமிழ் மொழி வீடியோ. தமிழ் எழுத்தில் எழுதவும்.",
    "kn": "ಇದು ಕನ್ನಡ ಭಾಷೆಯ ವೀಡಿಯೋ. ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ ಬರೆಯಿರಿ.",
    "ml": "ഇത് മലയാളം വീഡിയോ ആണ്. മലയാളം ലിപിയിൽ എഴുതുക.",
    "bn": "এটি বাংলা ভাষার ভিডিও। বাংলা লিপিতে লিখুন।",
    "mr": "हा मराठी भाषेचा व्हिडिओ आहे. देवनागरी लिपीत लिहा.",
    "en": "This is an English-language video.",
}


def build_initial_prompt(metadata: dict, language_code: str | None) -> str:
    """Whisper initial_prompt from language + title/channel keywords."""
    code = (language_code or "").split("-")[0].lower()
    lead = _PROMPT_LEAD.get(code, "")
    meta = metadata or {}
    keywords = []
    for value in (meta.get("title"), meta.get("channel")):
        text = clean_youtube_title(str(value or "")) \
            if value is meta.get("title") else _clean_segment_text(
                str(value or ""))
        if text and text.lower() not in {k.lower() for k in keywords}:
            keywords.append(text)
    prompt = " ".join(part for part in [lead, ". ".join(keywords)]
                      if part).strip()
    return prompt[:240].strip()


def _call_supported(func, *args, **kwargs):
    """Call func with only the kwargs its signature supports.

    Whisper engines differ (mlx has no beam_size, faster-whisper
    spells log_prob_threshold, ...); filtering by signature keeps
    one option set safe across engines and test fakes.
    """
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func(*args, **kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD
           for p in params.values()):
        return func(*args, **kwargs)
    return func(*args, **{k: v for k, v in kwargs.items()
                          if k in params})


def _is_bracket_only(text: str) -> bool:
    return bool(re.fullmatch(r"[\[(][^\])]{1,40}[\])]", text.strip()))


def normalize_segments(segments, offset: float = 0.0) -> list[dict]:
    """Normalise Whisper/caption segments; drop/trim hallucinations.

    Low-confidence no-speech segments (Whisper quality fields when the
    engine provides them) and repetition loops (music hallucinations
    like a syllable repeated for pages) never reach the book.
    """
    out = []
    for segment in segments or []:
        if isinstance(segment, dict):
            start = segment.get("start", segment.get("start_time", 0))
            end = segment.get("end", segment.get("end_time", start))
            text = segment.get("text", "")
            quality = {k: segment.get(k) for k in (
                "avg_logprob", "no_speech_prob", "compression_ratio")}
        else:
            start = getattr(segment, "start", 0)
            end = getattr(segment, "end", start)
            text = getattr(segment, "text", "")
            quality = {k: getattr(segment, k, None) for k in (
                "avg_logprob", "no_speech_prob", "compression_ratio")}
        text = _clean_segment_text(text)
        if not text or _is_bracket_only(text):
            continue
        try:
            no_speech = float(quality["no_speech_prob"]) \
                if quality["no_speech_prob"] is not None else None
            logprob = float(quality["avg_logprob"]) \
                if quality["avg_logprob"] is not None else None
            compression = float(quality["compression_ratio"]) \
                if quality["compression_ratio"] is not None else None
        except (TypeError, ValueError):
            no_speech = logprob = compression = None
        if no_speech is not None and no_speech > 0.6 and \
                (logprob is None or logprob < -1.0):
            continue
        if compression is not None and compression > 2.4 and \
                has_repetition_loop(text):
            text = trim_repetition(text)
        elif has_repetition_loop(text):
            trimmed = trim_repetition(text)
            # A segment that is only a loop is hallucination, not speech.
            if len(trimmed) < 12 and len(text) > 80:
                continue
            text = trimmed
        if not text:
            continue
        try:
            start_f = float(start or 0) + offset
            end_f = float(end or start or 0) + offset
        except (TypeError, ValueError):
            continue
        if end_f < start_f:
            end_f = start_f
        if out and (text == out[-1]["text"]
                    or text.startswith(out[-1]["text"] + " ")
                    or out[-1]["text"].startswith(text + " ")):
            if len(text) > len(out[-1]["text"]):
                out[-1]["text"] = text
            out[-1]["end"] = max(out[-1]["end"], end_f)
            continue
        entry = {"start": round(start_f, 3), "end": round(end_f, 3),
                 "text": text}
        for key, value in (("avg_logprob", logprob),
                           ("no_speech_prob", no_speech),
                           ("compression_ratio", compression)):
            if value is not None:
                entry[key] = value
        out.append(entry)
    return out


def _upload_date(info: dict) -> str:
    raw = str(info.get("upload_date") or info.get("release_date") or "")
    if re.fullmatch(r"\d{8}", raw):
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    return raw[:10]


def normalize_metadata(info: dict, ref: YouTubeRef | None = None) -> dict:
    info = info or {}
    video_id = str(info.get("id") or (ref.video_id if ref else ""))
    chapters = []
    for chapter in info.get("chapters") or []:
        if not isinstance(chapter, dict):
            continue
        try:
            start = float(chapter.get("start_time") or 0)
            end = chapter.get("end_time")
            end = float(end) if end is not None else None
        except (TypeError, ValueError):
            continue
        title = _clean_segment_text(chapter.get("title") or "")
        if title:
            chapters.append({"start": start, "end": end, "title": title})
    chapters.sort(key=lambda c: c["start"])
    subtitles = sorted((info.get("subtitles") or {}).keys())
    automatic = sorted((info.get("automatic_captions") or {}).keys())
    duration = info.get("duration")
    try:
        duration = float(duration) if duration is not None else None
    except (TypeError, ValueError):
        duration = None
    return {
        "id": video_id,
        "title": clean_youtube_title(info.get("title") or ""),
        "channel": _clean_segment_text(
            info.get("channel") or info.get("uploader") or ""),
        "upload_date": _upload_date(info),
        "duration": duration,
        "url": (f"https://www.youtube.com/watch?v={video_id}"
                if video_id else (ref.canonical_url if ref else "")),
        "description": str(info.get("description") or "")[:2000],
        "chapters": chapters,
        "language": str(info.get("language") or ""),
        "subtitle_languages": subtitles,
        "automatic_caption_languages": automatic,
        "is_live": bool(info.get("is_live")),
        "live_status": str(info.get("live_status") or ""),
        "availability": str(info.get("availability") or ""),
    }


def normalize_playlist(info: dict, ref: YouTubeRef,
                       max_videos: int = 20) -> dict:
    entries = []
    seen = set()
    for entry in (info or {}).get("entries") or []:
        if not isinstance(entry, dict):
            continue
        video_id = str(entry.get("id") or "")
        if not _VIDEO_ID_RE.fullmatch(video_id) or video_id in seen:
            continue
        seen.add(video_id)
        entries.append(normalize_metadata(entry))
    total = len(entries)
    return {
        "id": str((info or {}).get("id") or ref.playlist_id),
        "title": clean_youtube_title(
            (info or {}).get("title") or "", "YouTube playlist"),
        "channel": _clean_segment_text(
            (info or {}).get("channel") or (info or {}).get("uploader")
            or ""),
        "url": ref.canonical_url,
        "entries": entries[:max_videos],
        "total_entries": total,
        "truncated": total > max_videos,
        "max_videos": max_videos,
    }


def choose_caption_language(metadata: dict, source_language: str):
    """(language_code, automatic) for the caption fast path, or None."""
    manual = list(metadata.get("subtitle_languages") or [])
    automatic = list(metadata.get("automatic_caption_languages") or [])
    if source_language in LANGUAGE_CODES:
        preferred = [LANGUAGE_CODES[source_language]]
    else:
        preferred = []
        meta_lang = str(metadata.get("language") or "").split("-")[0]
        if meta_lang:
            preferred.append(meta_lang)
        preferred += ["te", "hi", "en", "sa"]

    def find(codes, wanted):
        for want in wanted:
            for code in codes:
                if code == want or code.startswith(want + "-") \
                        or code.startswith(want + "."):
                    return code
        return None

    code = find(manual, preferred)
    if code:
        return code, False
    code = find(automatic, preferred)
    if code:
        return code, True
    if source_language == "auto":
        if manual:
            return manual[0], False
        if automatic:
            return automatic[0], True
    return None


def _caption_time(value: str) -> float:
    value = value.strip().replace(",", ".")
    parts = value.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(parts[0])
    except ValueError:
        return 0.0


def parse_captions(text: str) -> list[dict]:
    """Parse WebVTT/SRT caption text into timestamped segments."""
    segments = []
    blocks = re.split(r"\n\s*\n", (text or "").replace("\r\n", "\n"))
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        timing = None
        cue_lines = []
        for line in lines:
            match = re.match(
                r"(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})\s*-->\s*"
                r"(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})", line)
            if match:
                timing = (_caption_time(match.group(1)),
                          _caption_time(match.group(2)))
            elif timing is not None:
                cue_lines.append(line)
        if timing and cue_lines:
            segments.append({"start": timing[0], "end": timing[1],
                             "text": " ".join(cue_lines)})
    return normalize_segments(segments)


class YtDlpClient:
    """yt-dlp through its Python API when present, else its CLI.

    Only the user-pasted YouTube URL is ever fetched. ``module`` and
    ``popen`` are injectable for tests; no test needs the network.
    """

    def __init__(self, module=None, binary: str | None = None,
                 popen=None, which=shutil.which, find_spec=None):
        self._module = module
        self._module_tried = module is not None
        self.binary = binary if binary is not None else (
            find_tool("yt-dlp", shutil.which)
            if which is shutil.which else which("yt-dlp"))
        self.popen = popen or subprocess.Popen
        self.find_spec = find_spec or importlib.util.find_spec

    @property
    def module(self):
        if not self._module_tried:
            self._module_tried = True
            importlib.invalidate_caches()
            if self.find_spec("yt_dlp") is not None:
                try:
                    self._module = importlib.import_module("yt_dlp")
                except Exception:
                    self._module = None
        return self._module

    @property
    def available(self) -> bool:
        return bool(self.module or self.binary)

    def _require(self):
        if not self.available:
            raise YouTubeError(
                "yt-dlp is missing, so YouTube audio cannot be fetched. "
                + SETUP_GUIDANCE)

    def _module_extract(self, url: str, options: dict) -> dict:
        opts = {"quiet": True, "no_warnings": True,
                "socket_timeout": 30, **options}
        try:
            with self.module.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                return dict(info or {})
        except YouTubeCancelled:
            raise
        except Exception as exc:
            raise YouTubeError(plain_youtube_error(str(exc))) from exc

    def _cli(self, args: list[str], progress=None, cancel_event=None,
             capture_json: bool = False):
        command = [self.binary] if self.binary else [
            sys.executable, "-m", "yt_dlp"]
        process = self.popen(
            command + args, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True)
        output = []
        last_percent = -1
        try:
            for line in process.stdout or []:
                output.append(line)
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    raise YouTubeCancelled(
                        "YouTube fetch stopped. Finished work is "
                        "checkpointed; Resume to continue.")
                match = re.search(r"\[download\]\s+(\d+(?:\.\d+)?)%", line)
                if match and progress:
                    percent = int(float(match.group(1)))
                    if percent != last_percent:
                        last_percent = percent
                        progress(percent)
            return_code = process.wait()
        except YouTubeCancelled:
            raise
        except Exception as exc:
            raise YouTubeError(plain_youtube_error(str(exc))) from exc
        text = "".join(output)
        if return_code != 0:
            raise YouTubeError(plain_youtube_error(text[-2000:]))
        if capture_json:
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                raise YouTubeError(
                    "YouTube metadata could not be read. Check the "
                    "link in a browser, then Resume.") from exc
        return text

    def extract_info(self, url: str, playlist: bool = False,
                     max_videos: int = 20, flat: bool = False) -> dict:
        self._require()
        if self.module:
            options = {"skip_download": True,
                       "noplaylist": not playlist,
                       "ignoreerrors": bool(playlist)}
            if playlist:
                options["playlistend"] = max_videos
            if flat:
                options["extract_flat"] = "in_playlist"
            return self._module_extract(url, options)
        args = ["--dump-single-json", "--no-warnings", "--skip-download"]
        if playlist:
            args += ["--playlist-end", str(max_videos), "--ignore-errors"]
            if flat:
                args.append("--flat-playlist")
        else:
            args.append("--no-playlist")
        args.append(url)
        return self._cli(args, capture_json=True)

    def download_audio(self, metadata: dict, dest_dir: Path,
                       progress=None, cancel_event=None) -> Path:
        self._require()
        dest_dir.mkdir(parents=True, exist_ok=True)
        template = str(dest_dir / "audio.%(ext)s")
        url = metadata["url"]
        if self.module:
            last_percent = [-1]

            def hook(status):
                if cancel_event is not None and cancel_event.is_set():
                    raise YouTubeCancelled(
                        "YouTube audio fetch stopped. Finished work is "
                        "checkpointed; Resume to continue.")
                if status.get("status") == "downloading" and progress:
                    total = status.get("total_bytes") or status.get(
                        "total_bytes_estimate")
                    done = status.get("downloaded_bytes") or 0
                    if total:
                        percent = int(done * 100 / total)
                        if percent != last_percent[0]:
                            last_percent[0] = percent
                            progress(percent)
                elif status.get("status") == "finished" and progress:
                    progress(100)

            opts = {
                "quiet": True, "no_warnings": True, "noplaylist": True,
                "format": "bestaudio/best", "outtmpl": template,
                "continuedl": True, "retries": 3, "fragment_retries": 3,
                "socket_timeout": 30, "progress_hooks": [hook],
            }
            try:
                with self.module.YoutubeDL(opts) as ydl:
                    ydl.extract_info(url, download=True)
            except YouTubeCancelled:
                raise
            except Exception as exc:
                raise YouTubeError(plain_youtube_error(str(exc))) from exc
        else:
            self._cli(
                ["--newline", "--no-warnings", "--no-playlist",
                 "-f", "bestaudio/best", "--continue", "-o", template, url],
                progress=progress, cancel_event=cancel_event)
        candidates = [p for p in dest_dir.glob("audio.*")
                      if p.is_file() and p.suffix not in {
                          ".json", ".part", ".vtt", ".srt", ".ytdl"}]
        if not candidates:
            raise YouTubeError(plain_youtube_error("no audio format"))
        return max(candidates, key=lambda p: p.stat().st_size)

    def download_captions(self, metadata: dict, dest_dir: Path,
                          language_code: str, cancel_event=None) -> Path:
        self._require()
        dest_dir.mkdir(parents=True, exist_ok=True)
        template = str(dest_dir / "captions.%(ext)s")
        url = metadata["url"]
        if self.module:
            def hook(status):
                if cancel_event is not None and cancel_event.is_set():
                    raise YouTubeCancelled(
                        "YouTube caption fetch stopped. Finished work "
                        "is checkpointed; Resume to continue.")

            opts = {
                "quiet": True, "no_warnings": True, "noplaylist": True,
                "skip_download": True, "writesubtitles": True,
                "writeautomaticsub": True,
                "subtitleslangs": [language_code, f"{language_code}.*"],
                "subtitlesformat": "vtt/best", "outtmpl": template,
                "socket_timeout": 30, "progress_hooks": [hook],
            }
            try:
                with self.module.YoutubeDL(opts) as ydl:
                    ydl.extract_info(url, download=True)
            except YouTubeCancelled:
                raise
            except Exception as exc:
                raise YouTubeError(plain_youtube_error(str(exc))) from exc
        else:
            self._cli(
                ["--no-warnings", "--no-playlist", "--skip-download",
                 "--write-subs", "--write-auto-subs",
                 "--sub-langs", f"{language_code},{language_code}.*",
                 "--sub-format", "vtt/best", "-o", template, url],
                cancel_event=cancel_event)
        candidates = sorted(
            [p for p in dest_dir.glob("captions*")
             if p.suffix.lower() in {".vtt", ".srt"}],
            key=lambda p: p.stat().st_size, reverse=True)
        if not candidates:
            raise YouTubeError(
                "No captions could be downloaded for this video. Turn "
                "off the Advanced captions option to transcribe the "
                "audio locally instead.")
        return candidates[0]


def fetch_youtube_metadata(url: str, max_videos: int = 20,
                           client: YtDlpClient | None = None) -> dict:
    """Metadata only (pre-check): no audio download, no transcription."""
    ref = parse_youtube_url(url)
    client = client or YtDlpClient()
    if ref.kind == "playlist":
        info = client.extract_info(ref.canonical_url, playlist=True,
                                   max_videos=max_videos, flat=True)
        playlist = normalize_playlist(info, ref, max_videos)
        return {"kind": "playlist", "ref": ref.__dict__,
                "playlist": playlist, "videos": playlist["entries"],
                "title": playlist["title"]}
    info = client.extract_info(ref.canonical_url)
    metadata = normalize_metadata(info, ref)
    return {"kind": "video", "ref": ref.__dict__, "videos": [metadata],
            "title": metadata["title"]}


class LocalTranscriber:
    """Lazy local Whisper adapter (mlx / faster / openai)."""

    def __init__(self, engine: str, model: str, log=print,
                 module_loader=None):
        self.engine = engine
        self.model = model
        self.log = log
        self.module_loader = module_loader or importlib.import_module
        self._loaded = None

    def _load(self):
        if self._loaded is not None:
            return self._loaded
        size = TRANSCRIPTION_MODELS.get(self.model, {}).get("size_mb")
        self.log(
            f"Loading local transcription model {self.model} "
            f"({self.engine}"
            + (f", ~{size} MB" if size else "")
            + "); first use downloads it once, then it runs locally/"
              "offline. Keep the Mac awake.")
        started = time.monotonic()
        try:
            if self.engine == "mlx-whisper":
                self._loaded = self.module_loader("mlx_whisper")
            elif self.engine == "faster-whisper":
                module = self.module_loader("faster_whisper")
                if platform.system() == "Darwin":
                    self._loaded = module.WhisperModel(
                        self.model, device="cpu", compute_type="int8")
                else:
                    self._loaded = module.WhisperModel(
                        self.model, device="auto", compute_type="default")
            elif self.engine == "openai-whisper":
                module = self.module_loader("whisper")
                self._loaded = module.load_model(self.model)
            else:
                raise YouTubeError(
                    f"Unknown transcription engine {self.engine!r}. "
                    + SETUP_GUIDANCE)
        except YouTubeError:
            raise
        except Exception as exc:
            raise YouTubeError(
                f"Local transcription model {self.model} "
                f"({self.engine}) could not be loaded/downloaded: {exc}. "
                "Check internet for the first download and disk space, "
                "then Resume; finished work is kept.") from exc
        self.log(
            f"Transcription model ready in "
            f"{time.monotonic() - started:.0f}s")
        return self._loaded

    def transcribe(self, audio_path: Path, language_code: str | None,
                   offset: float = 0.0,
                   initial_prompt: str | None = None) -> dict:
        loaded = self._load()
        # Forced language (never auto when title/metadata/user named
        # one) + initial prompt + deterministic decoding: temperature
        # 0 and beam search where the engine supports them.  Options
        # are signature-filtered per engine.
        common = {
            "language": language_code or None,
            "initial_prompt": initial_prompt or None,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
        }
        try:
            if self.engine == "mlx-whisper":
                result = _call_supported(
                    loaded.transcribe, str(audio_path),
                    path_or_hf_repo=f"mlx-community/whisper-{self.model}",
                    word_timestamps=False, verbose=False,
                    temperature=0.0, logprob_threshold=-1.0, **common)
                return {
                    "segments": normalize_segments(
                        result.get("segments") or [], offset),
                    "language": str(result.get("language") or ""),
                }
            if self.engine == "faster-whisper":
                segments, info = _call_supported(
                    loaded.transcribe, str(audio_path),
                    vad_filter=True, beam_size=5, best_of=5,
                    temperature=0.0, log_prob_threshold=-1.0, **common)
                return {
                    "segments": normalize_segments(list(segments), offset),
                    "language": str(getattr(info, "language", "") or ""),
                }
            result = _call_supported(
                loaded.transcribe, str(audio_path),
                fp16=False, verbose=False, temperature=0.0,
                beam_size=5, best_of=5, logprob_threshold=-1.0,
                **common)
            return {
                "segments": normalize_segments(
                    result.get("segments") or [], offset),
                "language": str(result.get("language") or ""),
            }
        except YouTubeError:
            raise
        except Exception as exc:
            raise YouTubeError(
                f"Local transcription failed for {audio_path.name}: "
                f"{exc}. Resume to retry this chunk; finished chunks "
                "are kept. A smaller transcription model may help on "
                "a busy Mac.") from exc

def create_transcriber(engine: str = "auto", model: str = "large-v3",
                       log=print, status: dict | None = None,
                       module_loader=None) -> LocalTranscriber:
    status = status or youtube_setup_status()
    selected = status.get("engine") or ""
    if engine and engine != "auto":
        if engine not in (status.get("engines") or []):
            raise YouTubeError(
                f"Transcription engine {engine} is not installed. "
                + SETUP_GUIDANCE)
        selected = engine
    if not selected:
        raise YouTubeError(
            "No local transcription engine is installed "
            "(mlx-whisper / faster-whisper / openai-whisper). "
            + SETUP_GUIDANCE)
    return LocalTranscriber(selected, model, log=log,
                            module_loader=module_loader)


def estimate_transcription_minutes(duration_seconds: float,
                                   engine: str = "",
                                   model: str = "large-v3") -> dict:
    """Rough local transcription time range (realtime factors)."""
    minutes = max(0.0, float(duration_seconds or 0) / 60.0)
    factors = {
        ("mlx-whisper", "tiny"): 60, ("mlx-whisper", "base"): 45,
        ("mlx-whisper", "small"): 30, ("mlx-whisper", "medium"): 18,
        ("mlx-whisper", "large-v3-turbo"): 20,
        ("mlx-whisper", "large-v3"): 8,
        ("faster-whisper", "tiny"): 12, ("faster-whisper", "base"): 9,
        ("faster-whisper", "small"): 5, ("faster-whisper", "medium"): 2.5,
        ("faster-whisper", "large-v3-turbo"): 2,
        ("faster-whisper", "large-v3"): 1,
        ("openai-whisper", "tiny"): 8, ("openai-whisper", "base"): 6,
        ("openai-whisper", "small"): 3, ("openai-whisper", "medium"): 1.5,
        ("openai-whisper", "large-v3-turbo"): 1.2,
        ("openai-whisper", "large-v3"): 0.7,
    }
    factor = factors.get((engine, model), 3)
    likely = minutes / factor if factor else minutes
    return {"minutes_low": round(likely * 0.6, 1),
            "minutes_likely": round(likely, 1),
            "minutes_high": round(likely * 2.0, 1),
            "realtime_factor": factor}


def _check_cancelled(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise YouTubeCancelled(
            "YouTube processing stopped. Downloaded audio and finished "
            "transcript chunks are checkpointed; Resume to continue.")


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _split_audio(audio_path: Path, video_dir: Path, duration: float | None,
                 log, cancel_event=None, ffmpeg: str | None = None,
                 runner=None) -> list[dict]:
    """Split audio into 10-minute WAV chunks (checkpointed)."""
    chunks_dir = video_dir / "chunks"
    manifest_path = video_dir / "chunks.json"
    audio_fp = fingerprint({
        "name": audio_path.name, "size": audio_path.stat().st_size,
        "duration": duration, "chunk_seconds": CHUNK_SECONDS})
    manifest = _read_json(manifest_path)
    if isinstance(manifest, dict) \
            and manifest.get("fingerprint") == audio_fp \
            and manifest.get("chunks") \
            and all((video_dir / c["path"]).exists()
                    for c in manifest["chunks"]):
        log("YouTube audio chunks checkpoint reused")
        return manifest["chunks"]
    ffmpeg = ffmpeg or find_tool("ffmpeg")
    if not ffmpeg:
        raise YouTubeError(
            "ffmpeg is missing, so YouTube audio cannot be split/"
            "decoded locally. " + SETUP_GUIDANCE)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in chunks_dir.glob("chunk-*.wav"):
        old.unlink()
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000",
               "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
               "-reset_timestamps", "1", str(chunks_dir / "chunk-%04d.wav")]
    log("Splitting YouTube audio into 10-minute transcription chunks")
    if runner is not None:
        result = runner(command)
        return_code = getattr(result, "returncode", 0)
        stderr = getattr(result, "stderr", "") or ""
    else:
        process = subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True)
        while process.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                process.terminate()
                raise YouTubeCancelled(
                    "YouTube audio splitting stopped; Resume to continue.")
            time.sleep(0.2)
        stderr = process.stderr.read() if process.stderr else ""
        return_code = process.returncode
    files = sorted(chunks_dir.glob("chunk-*.wav"))
    if return_code != 0 or not files:
        raise YouTubeError(
            "ffmpeg could not decode this YouTube audio"
            + (f": {stderr.strip()[:300]}" if stderr.strip() else "")
            + ". The audio may be corrupt or silent; Resume retries, "
              "or choose another video.")
    chunks = []
    for index, path in enumerate(files):
        start = index * CHUNK_SECONDS
        end = start + CHUNK_SECONDS
        if duration:
            end = min(end, float(duration))
        chunks.append({"index": index, "start": start, "end": end,
                       "path": str(path.relative_to(video_dir))})
    atomic_write_json(manifest_path,
                      {"fingerprint": audio_fp, "chunks": chunks})
    return chunks


def _transcribe_video(metadata: dict, video_dir: Path, client,
                      transcriber, source_language: str, use_captions: bool,
                      sample_limit: float | None, log,
                      cancel_event=None, ffmpeg=None, runner=None) -> dict:
    """Fetch + transcribe one video; returns its transcript record."""
    video_id = metadata["id"]
    title = metadata["title"]
    if metadata.get("is_live") or metadata.get("live_status") in {
            "is_live", "is_upcoming"}:
        raise YouTubeError(plain_youtube_error(
            "live stream not started/upcoming premiere"))
    language_code = LANGUAGE_CODES.get(source_language)
    language_source = "selected in Web UI" if language_code else ""
    if not language_code:
        hint = metadata_language_hint(metadata)
        if hint:
            language_code = LANGUAGE_CODES.get(hint)
            if language_code:
                language_source = "title/metadata"
                log(f"YouTube language hint from title/metadata: {hint} "
                    "(forced for local transcription, not auto-detect)")
    initial_prompt = build_initial_prompt(metadata, language_code)
    duration = metadata.get("duration")

    if use_captions:
        choice = choose_caption_language(metadata, source_language)
        if choice:
            code, automatic = choice
            log(f"YouTube captions fast path: using "
                f"{'automatic' if automatic else 'manual'} captions "
                f"({code}) for {title!r} instead of audio transcription")
            caption_files = sorted(
                video_dir.glob("captions*"),
                key=lambda p: p.stat().st_size if p.exists() else 0,
                reverse=True)
            caption_path = next(
                (p for p in caption_files
                 if p.suffix.lower() in {".vtt", ".srt"}), None)
            if caption_path is None:
                _check_cancelled(cancel_event)
                caption_path = client.download_captions(
                    metadata, video_dir, code,
                    cancel_event=cancel_event)
            else:
                log("YouTube captions checkpoint reused")
            segments = parse_captions(
                caption_path.read_text(encoding="utf-8", errors="replace"))
            if sample_limit is not None:
                segments = [s for s in segments
                            if s["start"] < sample_limit]
            if segments:
                record = {
                    "metadata": metadata, "segments": segments,
                    "language": code.split("-")[0],
                    "transcript_source": "captions",
                    "sample_truncated": sample_limit is not None,
                }
                atomic_write_json(video_dir / "transcript.json", record)
                log(f"YouTube captions ready: {len(segments)} segment(s) "
                    f"for {title!r}")
                return record
            log("YouTube captions were empty; falling back to local "
                "audio transcription")
        else:
            log("No suitable YouTube captions for the chosen language; "
                "falling back to local audio transcription (default)")

    # Audio path (default).
    audio_marker = _read_json(video_dir / "audio.json")
    audio_path = None
    if isinstance(audio_marker, dict) and audio_marker.get("path"):
        candidate = video_dir / audio_marker["path"]
        if candidate.exists() and candidate.stat().st_size == \
                audio_marker.get("size"):
            audio_path = candidate
            log(f"YouTube audio checkpoint reused for {title!r} "
                f"({candidate.stat().st_size / 1e6:.1f} MB)")
    if audio_path is None:
        _check_cancelled(cancel_event)
        log(f"Fetching YouTube audio: {title!r} "
            f"({format_duration(duration)})")

        def progress(percent):
            log(f"Fetching YouTube audio: {percent}%")

        audio_path = client.download_audio(
            metadata, video_dir, progress=progress,
            cancel_event=cancel_event)
        atomic_write_json(video_dir / "audio.json", {
            "video_id": video_id, "path": audio_path.name,
            "size": audio_path.stat().st_size, "duration": duration})
        log(f"YouTube audio fetched: {audio_path.name} "
            f"({audio_path.stat().st_size / 1e6:.1f} MB)")

    chunks = _split_audio(audio_path, video_dir, duration, log,
                          cancel_event=cancel_event, ffmpeg=ffmpeg,
                          runner=runner)
    needed = [c for c in chunks
              if sample_limit is None or c["start"] < sample_limit]
    engine = getattr(transcriber, "engine", "local-whisper")
    model = getattr(transcriber, "model", "")
    log("YouTube transcription settings: "
        f"engine={engine} model={model} "
        f"language={language_code or 'auto'}"
        + (f" (forced, {language_source})" if language_code else "")
        + ", temperature=0, beam_size=5 where supported, "
          "condition_on_previous_text=off"
        + (f", initial_prompt={initial_prompt!r}"
           if initial_prompt else ", no initial prompt"))
    if language_code in {"te", "hi", "ta", "kn", "ml", "bn", "mr",
                         "sa"} and model == "large-v3-turbo":
        log("YouTube transcription note: Large v3 (not Turbo) is "
            "recommended for Telugu/Indic speech, singing and music; "
            "select it on Resume to re-transcribe with it (slower, "
            "~3.1 GB first download).")
    segments: list[dict] = []
    detected = ""
    for position, chunk in enumerate(needed, 1):
        _check_cancelled(cancel_event)
        chunk_path = video_dir / chunk["path"]
        fp_data = {
            "video_id": video_id, "chunk": chunk["index"],
            "start": chunk["start"], "end": chunk["end"],
            "audio_size": audio_path.stat().st_size,
            "engine": engine, "model": model,
            "language": language_code or "auto"}
        fp = fingerprint({**fp_data, "anti_hallucination": 2,
                          "initial_prompt": initial_prompt,
                          "temperature": 0, "beam_size": 5})
        legacy_fp = fingerprint({**fp_data, "anti_hallucination": 1})
        legacy_plain_fp = fingerprint(fp_data)
        # Older checkpoints used language auto even with a metadata hint.
        legacy_auto_fp = fingerprint({**fp_data, "language": "auto"})
        checkpoint_path = video_dir / f"transcript-chunk-{chunk['index']:04d}.json"
        saved = _read_json(checkpoint_path)
        saved_segments = saved.get("segments") if isinstance(saved, dict) \
            else None
        saved_text = " ".join(str(x.get("text") or "")
                              for x in saved_segments or []
                              if isinstance(x, dict))
        counts = script_counts(saved_text)
        saved_script, saved_ratio = dominant_script(saved_text)
        expected_script = {
            "te": "telugu", "ta": "tamil", "hi": "devanagari",
            "sa": "devanagari", "mr": "devanagari", "kn": "kannada",
            "ml": "malayalam", "bn": "bengali", "en": "latin",
        }.get(language_code or "")
        # Stored-ta repair: title/metadata now hint Telugu (te) but the
        # checkpointed chunk is Tamil-script (or another Indic script)
        # Whisper gibberish.  Re-transcribe it with the te hint instead
        # of reusing it and failing translation paragraph by paragraph.
        script_mismatch = bool(
            expected_script and saved_script
            and saved_script != expected_script
            and saved_script != "latin"
            and saved_ratio >= 0.5
            and counts.get(saved_script, 0) > 40)
        garbled_issue = garbled_transcript_issue(
            saved_text,
            CODE_TO_LANGUAGE.get(language_code or "", "telugu")
            if language_code else "")
        bad_saved = bool(saved_segments) and (
            has_repetition_loop(saved_text) or script_mismatch
            or bool(garbled_issue)
            or (language_code == "te" and counts["tamil"] > 40
                and counts["tamil"] > counts["telugu"] * 2))
        if isinstance(saved, dict) and saved.get("fingerprint") in {
                fp, legacy_fp, legacy_plain_fp, legacy_auto_fp} \
                and isinstance(saved_segments, list) and not bad_saved:
            chunk_segments = normalize_segments(saved_segments)
            detected = detected or str(saved.get("language") or "")
            log(f"Transcribing YouTube audio: chunk {position}/"
                f"{len(needed)} checkpoint reused "
                f"({format_timestamp(chunk['start'])}-"
                f"{format_timestamp(chunk['end'])})")
        else:
            if bad_saved:
                log(f"YouTube transcript repair: chunk {position}/"
                    f"{len(needed)} looked garbled"
                    + (f" ({garbled_issue})" if garbled_issue else
                       " (repetition/language problem)")
                    + "; re-transcribing it reusing the downloaded "
                      "audio, with forced language"
                    + (f" {language_code}" if language_code else " auto")
                    + ", initial prompt and temperature=0/beam=5")
            percent = int((position - 1) * 100 / max(len(needed), 1))
            log(f"Transcribing YouTube audio: {percent}% "
                f"(chunk {position}/{len(needed)}, "
                f"{format_timestamp(chunk['start'])}-"
                f"{format_timestamp(chunk['end'])}, {engine} {model})")
            result = _call_supported(
                transcriber.transcribe, chunk_path, language_code,
                offset=chunk["start"], initial_prompt=initial_prompt)
            chunk_segments = normalize_segments(result.get("segments") or [])
            detected = detected or str(result.get("language") or "")
            atomic_write_json(checkpoint_path, {
                "fingerprint": fp, "segments": chunk_segments,
                "language": detected, "engine": engine, "model": model,
                "forced_language": language_code or "",
                "initial_prompt": initial_prompt})
            log(f"Transcribing YouTube audio: "
                f"{int(position * 100 / max(len(needed), 1))}% "
                f"(chunk {position}/{len(needed)} done, "
                f"{len(chunk_segments)} segment(s))")
        segments.extend(chunk_segments)
    if sample_limit is not None:
        segments = [s for s in segments if s["start"] < sample_limit]
    segments = normalize_segments(segments)
    if not segments:
        raise YouTubeError(
            "No speech was transcribed from this YouTube audio. It may "
            "be silent/music-only, or the chosen language/model could "
            "not hear it. Try Source language Auto or a larger "
            "transcription model, then Resume.")
    hint = metadata_language_hint(metadata)
    text_all = " ".join(x["text"] for x in segments)
    script_name, script_ratio = dominant_script(text_all)
    if hint:
        # Explicit title/metadata language re-evaluated every run: it
        # overrides a stored/detected code (e.g. ta) and a mismatched
        # transcript script.  Paragraph generation still script-checks
        # each paragraph, so Tamil-script text is never passed through
        # as Telugu.
        record_language = LANGUAGE_CODES.get(hint, "")
        if script_name and script_name != hint and script_ratio >= 0.5:
            log(f"YouTube language re-evaluated: title/metadata hint "
                f"{hint} overrides transcript script {script_name} / "
                f"detected {detected or 'unknown'}")
    elif script_ratio >= 0.5 and script_name in CODE_TO_LANGUAGE.values():
        record_language = LANGUAGE_CODES.get(script_name, "")
    else:
        record_language = detected.split("-")[0] if detected else ""
    record = {
        "metadata": metadata, "segments": segments,
        "language": record_language,
        "transcript_source": "audio",
        "engine": engine, "model": model,
        "sample_truncated": sample_limit is not None,
    }
    atomic_write_json(video_dir / "transcript.json", record)
    log(f"YouTube transcript ready: {len(segments)} segment(s) for "
        f"{title!r} (language: {record['language'] or 'unknown'})")
    return record


def load_youtube_book(url: str, work_dir: Path, *,
                      source_language: str = "auto",
                      use_captions: bool = False,
                      transcription_engine: str = "auto",
                      transcription_model: str = "large-v3",
                      max_videos: int = 20,
                      sample_mode: bool = False,
                      sample_minutes: int = 10,
                      log=print, cancel_event=None,
                      client=None, transcriber=None,
                      status: dict | None = None,
                      ffmpeg=None, runner=None) -> dict:
    """Fetch + transcribe a video/playlist into a transcript record.

    ``work_dir`` is the job checkpoint's ``youtube`` folder. All
    downloads/transcript chunks there are reused on Resume.
    """
    ref = parse_youtube_url(url)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    status = status or youtube_setup_status()
    client = client or YtDlpClient()
    if not getattr(client, "available", True):
        raise YouTubeError(
            "yt-dlp is missing, so YouTube audio cannot be fetched. "
            + SETUP_GUIDANCE)
    if not use_captions:
        if not status.get("ffmpeg") and not ffmpeg:
            raise YouTubeError(
                "ffmpeg is missing, so YouTube audio cannot be split/"
                "decoded locally. " + SETUP_GUIDANCE)
        if transcriber is None:
            transcriber = create_transcriber(
                transcription_engine, transcription_model, log=log,
                status=status)
    elif transcriber is None and status.get("audio_ready"):
        # Captions may fall back to audio; prepare the transcriber only
        # if the local engine exists (created lazily, model not loaded).
        try:
            transcriber = create_transcriber(
                transcription_engine, transcription_model, log=log,
                status=status)
        except YouTubeError:
            transcriber = None

    playlist = None
    if ref.kind == "playlist":
        log(f"Fetching YouTube playlist metadata (max {max_videos} "
            f"video(s)): {ref.canonical_url}")
        info = client.extract_info(ref.canonical_url, playlist=True,
                                   max_videos=max_videos, flat=True)
        playlist = normalize_playlist(info, ref, max_videos)
        entries = playlist["entries"]
        if not entries:
            raise YouTubeError(
                "No videos were found in that YouTube playlist. It may "
                "be private/empty; check the link in a browser.")
        if playlist["truncated"]:
            log(f"YouTube playlist has {playlist['total_entries']} "
                f"video(s); processing the first {max_videos} "
                "(Maximum playlist videos in Advanced options)")
        title = playlist["title"]
    else:
        entries = [{"id": ref.video_id, "title": "YouTube video",
                    "url": ref.canonical_url}]
        title = "YouTube video"

    if sample_mode:
        entries = entries[:1]
        log(f"YouTube sample mode: first video, first "
            f"{sample_minutes} minute(s) only")
    sample_limit = sample_minutes * 60 if sample_mode else None

    videos = []
    failures = []
    for index, entry in enumerate(entries, 1):
        _check_cancelled(cancel_event)
        video_id = entry["id"]
        video_dir = work_dir / video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        saved_metadata = _read_json(video_dir / "metadata.json")
        if isinstance(saved_metadata, dict) \
                and saved_metadata.get("id") == video_id \
                and saved_metadata.get("title"):
            metadata = saved_metadata
            metadata["title"] = clean_youtube_title(
                metadata.get("title") or "")
            log(f"YouTube metadata checkpoint reused: "
                f"{metadata['title']!r}")
        else:
            log(f"Fetching YouTube metadata {index}/{len(entries)}: "
                f"{entry.get('title') or video_id}")
            try:
                info = client.extract_info(
                    f"https://www.youtube.com/watch?v={video_id}")
                metadata = normalize_metadata(info)
            except YouTubeCancelled:
                raise
            except Exception as exc:
                message = plain_youtube_error(str(exc))
                if ref.kind == "video" or len(entries) == 1:
                    raise YouTubeError(message) from exc
                metadata = normalize_metadata(entry)
                failures.append({"video_id": video_id,
                                 "title": metadata["title"],
                                 "error": message})
                videos.append({
                    "metadata": metadata, "segments": [],
                    "language": "", "transcript_source": "failed",
                    "error": message})
                log(f"YouTube video skipped (kept as a gap chapter): "
                    f"{metadata['title']!r}: {message}")
                continue
            atomic_write_json(video_dir / "metadata.json", metadata)
        if ref.kind == "video":
            title = metadata["title"]
        log(f"YouTube video {index}/{len(entries)}: "
            f"{metadata['title']!r} · {metadata.get('channel') or 'unknown channel'}"
            f" · {format_duration(metadata.get('duration'))}")
        try:
            if transcriber is None:
                # Caption mode without a local engine: captions or a
                # plain setup error from the fallback path.
                class _MissingTranscriber:
                    engine = "none"
                    model = ""

                    def transcribe(self, *args, **kwargs):
                        raise YouTubeError(
                            "No local transcription engine is installed "
                            "and captions were unavailable. "
                            + SETUP_GUIDANCE)
                active_transcriber = _MissingTranscriber()
            else:
                active_transcriber = transcriber
            record = _transcribe_video(
                metadata, video_dir, client, active_transcriber,
                source_language, use_captions, sample_limit, log,
                cancel_event=cancel_event, ffmpeg=ffmpeg, runner=runner)
        except YouTubeCancelled:
            raise
        except Exception as exc:
            message = plain_youtube_error(str(exc))
            if ref.kind == "video" or len(entries) == 1:
                raise YouTubeError(message) from exc
            failures.append({"video_id": video_id,
                             "title": metadata["title"],
                             "error": message})
            record = {"metadata": metadata, "segments": [],
                      "language": "", "transcript_source": "failed",
                      "error": message}
            log(f"YouTube video skipped (kept as a gap chapter): "
                f"{metadata['title']!r}: {message}")
        videos.append(record)

    successful = [v for v in videos if v.get("segments")]
    if not successful:
        first = failures[0]["error"] if failures else (
            "No speech could be transcribed from this YouTube source.")
        raise YouTubeError(first)

    detected_language = source_language
    language_hint = ""
    transcript_script = ""
    if source_language == "auto":
        text = " ".join(s["text"] for v in successful
                        for s in v["segments"])
        script_name, script_ratio = dominant_script(text)
        transcript_script = script_name
        hints = [metadata_language_hint(v.get("metadata") or {})
                 for v in successful]
        hint = max(set([h for h in hints if h]),
                   key=hints.count) if any(hints) else ""
        language_hint = hint
        codes = [v.get("language") for v in successful if v.get("language")]
        code = max(set(codes), key=codes.count) if codes else ""
        if hint:
            # Re-evaluated from title/metadata on every Resume: a
            # stored ta detection never survives a Telugu title hint.
            detected_language = hint
        elif script_ratio >= 0.5 and script_name in \
                CODE_TO_LANGUAGE.values():
            detected_language = script_name
        elif code:
            detected_language = CODE_TO_LANGUAGE.get(code, code)
        elif script_name == "devanagari":
            detected_language = "hindi"
        else:
            detected_language = "english"
        log(f"YouTube spoken language auto-detected: {detected_language}"
            + (f" (metadata hint: {hint})" if hint else "")
            + (f"; transcript script: {script_name}"
               if script_name else ""))

    if playlist:
        source_note = (
            f"Source YouTube playlist: {playlist['title']}; "
            f"{len(entries)} video(s) processed"
            + (f" of {playlist['total_entries']}"
               if playlist["truncated"] else "")
            + f"; {playlist['url']}")
    else:
        meta = successful[0]["metadata"]
        bits = [f"Source YouTube video: {meta['title']}"]
        if meta.get("channel"):
            bits.append(f"Channel: {meta['channel']}")
        if meta.get("upload_date"):
            bits.append(f"Date: {meta['upload_date']}")
        bits.append(f"Duration: {format_duration(meta.get('duration'))}")
        bits.append(meta["url"])
        source_note = "; ".join(bits)

    data = {
        "kind": ref.kind,
        "ref": ref.__dict__,
        "title": title,
        "playlist": playlist,
        "videos": videos,
        "failures": failures,
        "detected_language": detected_language,
        "language_hint": language_hint,
        "transcript_script": transcript_script,
        "source_note": source_note,
        "sample_mode": sample_mode,
        "sample_minutes": sample_minutes if sample_mode else None,
        "transcript_source": successful[0].get("transcript_source", "audio"),
    }
    data["text"] = transcript_text(data)
    atomic_write_json(work_dir / "source.json", {
        key: data[key] for key in (
            "kind", "ref", "title", "playlist", "failures",
            "detected_language", "source_note", "sample_mode",
            "sample_minutes", "transcript_source")})
    return data


def transcript_text(data: dict) -> str:
    """Human-readable timestamped transcript for downloads/chat."""
    lines = []
    for video in data.get("videos") or []:
        meta = video.get("metadata") or {}
        lines.append(f"# {meta.get('title') or 'YouTube video'}")
        if meta.get("channel"):
            lines.append(f"Channel: {meta['channel']}")
        if meta.get("url"):
            lines.append(meta["url"])
        if video.get("error"):
            lines.append(f"[Not transcribed: {video['error']}]")
        for segment in video.get("segments") or []:
            lines.append(
                f"[{format_timestamp(segment['start'])}] "
                f"{segment['text']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _split_long_text(text: str, limit: int = 1400) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.!?।॥])\s+", text)
    parts, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > limit:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
        while len(current) > limit:
            cut = current.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            parts.append(current[:cut].strip())
            current = current[cut:].strip()
    if current:
        parts.append(current)
    return [p for p in parts if p]


def _paragraphs_for_segments(segments: list[dict]) -> list[dict]:
    """Merge transcript segments into readable prose paragraphs."""
    paragraphs = []
    current: list[dict] = []

    def flush():
        if not current:
            return
        text = " ".join(s["text"] for s in current)
        text = re.sub(r"\s+", " ", text).strip()
        for part in _split_long_text(text):
            if part and not is_tiny_noncontent(part):
                paragraphs.append({
                    "start": current[0]["start"],
                    "end": current[-1]["end"],
                    "text": part,
                })
        current.clear()

    for segment in segments:
        if current:
            joined = " ".join(s["text"] for s in current)
            gap = segment["start"] - current[-1]["end"]
            span = current[-1]["end"] - current[0]["start"]
            sentence_end = bool(re.search(r"[.!?।॥][\"'”’)]?$", joined))
            if len(joined) >= 900 or span >= 120 or (
                    sentence_end and len(joined) >= 420) or (
                    gap > 3.0 and len(joined) >= 260):
                flush()
        current.append(segment)
    flush()
    return paragraphs


def segment_youtube(data: dict, source_language: str,
                    section_minutes: int = 10) -> tuple[list[Chapter], list[Verse]]:
    """Chapters/paragraphs from a transcript record.

    Single video: YouTube chapters when present, otherwise time-based
    sections. Playlist: one chapter per video (failed videos kept as
    honest gap chapters). Paragraphs keep timestamps/deep links.
    """
    chapters: list[Chapter] = []
    verses: list[Verse] = []
    section_seconds = max(1, section_minutes) * 60
    playlist = data.get("kind") == "playlist"

    def add_chapter(title: str, metadata: dict, start, end) -> Chapter:
        chapter = Chapter(
            index=len(chapters) + 1,
            title_devanagari=title, title_telugu=title,
            title_source=title, title_translation=title,
            timestamp_start=start, timestamp_end=end,
            timestamp_label=format_timestamp(start)
            if start is not None else "",
            source_url=metadata.get("url", ""))
        chapters.append(chapter)
        return chapter

    def add_paragraphs(chapter: Chapter, metadata: dict,
                       segments: list[dict]):
        number = 0
        for paragraph in _paragraphs_for_segments(segments):
            number += 1
            start = paragraph["start"]
            verses.append(Verse(
                id=f"v{len(verses) + 1:06d}",
                global_index=len(verses) + 1,
                chapter_index=chapter.index,
                number=str(number),
                devanagari=paragraph["text"],
                source_text=paragraph["text"],
                source_language=source_language,
                timestamp_start=start,
                timestamp_end=paragraph["end"],
                timestamp_label=format_timestamp(start),
                source_url=(f"{metadata.get('url', '')}&t={int(start)}s"
                            if metadata.get("url") else ""),
                kind="paragraph", status="pending"))

    for video in data.get("videos") or []:
        metadata = video.get("metadata") or {}
        segments = video.get("segments") or []
        duration = metadata.get("duration") or (
            segments[-1]["end"] if segments else 0)
        if video.get("error") or not segments:
            chapter = add_chapter(metadata.get("title") or "YouTube video",
                                  metadata, 0, duration)
            verses.append(Verse(
                id=f"v{len(verses) + 1:06d}",
                global_index=len(verses) + 1,
                chapter_index=chapter.index, number="1",
                devanagari=UNREADABLE, source_text=UNREADABLE,
                source_language=source_language,
                note=video.get("error") or "No transcript for this video.",
                timestamp_start=0, timestamp_label="00:00",
                source_url=metadata.get("url", ""),
                kind="unreadable", status="unreadable"))
            continue
        if playlist:
            chapter = add_chapter(metadata.get("title") or "YouTube video",
                                  metadata, 0, duration)
            add_paragraphs(chapter, metadata, segments)
            continue
        video_chapters = [
            c for c in metadata.get("chapters") or []
            if c.get("title") and c.get("start", 0) < (duration or 1e18)]
        if video_chapters:
            if video_chapters[0]["start"] > 5:
                video_chapters = [{
                    "start": 0, "end": video_chapters[0]["start"],
                    "title": metadata.get("title") or "Introduction",
                }] + video_chapters
            for position, item in enumerate(video_chapters):
                start = float(item["start"])
                end = item.get("end")
                if end is None:
                    end = (video_chapters[position + 1]["start"]
                           if position + 1 < len(video_chapters)
                           else duration)
                chapter = add_chapter(item["title"], metadata, start, end)
                add_paragraphs(
                    chapter, metadata,
                    [s for s in segments if start <= s["start"] < float(end)])
        elif duration and duration > section_seconds:
            start = 0.0
            part = 1
            while start < duration:
                end = min(duration, start + section_seconds)
                title = (f"Section {part} "
                         f"({format_timestamp(start)}–"
                         f"{format_timestamp(end)})")
                chapter = add_chapter(title, metadata, start, end)
                add_paragraphs(
                    chapter, metadata,
                    [s for s in segments if start <= s["start"] < end])
                start = end
                part += 1
        else:
            chapter = add_chapter(metadata.get("title") or "YouTube video",
                                  metadata, 0, duration)
            add_paragraphs(chapter, metadata, segments)

    # Drop chapters that ended up with no paragraphs (e.g. a chapter
    # marker after the last spoken segment), renumbering the rest.
    retained = {v.chapter_index for v in verses}
    kept = [c for c in chapters if c.index in retained]
    renumber = {c.index: i for i, c in enumerate(kept, 1)}
    for chapter in kept:
        chapter.index = renumber[chapter.index]
    for verse in verses:
        verse.chapter_index = renumber[verse.chapter_index]
    return kept, verses
