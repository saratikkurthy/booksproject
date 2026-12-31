"""Telugu script -> photorealistic-motion MP4.

Default visual = "real" (NOT cartoon): each scene is a photorealistic
still -- user photo first, then local AI photoreal image (diffusers, if
installed), then a photographic atmosphere backdrop -- brought to life
with cinematic camera motion (smooth push-in / pull-out / pan / crane),
parallax mist + bokeh light, film grain, vignette and cross-fades.
An optional local AI video model (LTX/Wan/CogVideoX/Hunyuan) can generate
true moving clips per scene; any failure falls back to still + camera
motion and is logged.  Cartoon illustration only if visual="cartoon".
"""
from __future__ import annotations
import json, math, random, shutil, subprocess, tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from . import ai_images, art, music, photo, tts
from .script_parse import Script, allocate_durations, parse_script

ASPECTS = {
    "16:9": (1280, 720), "9:16": (720, 1280), "1:1": (960, 960), "4:5": (864, 1080),
}
VISUALS = ("real", "photos", "ai", "backdrop", "cartoon")
OVERSCAN = 1.30


@dataclass
class Options:
    duration: float = 60.0
    aspect: str = "16:9"
    quality: str = "720"
    style: str = "cinematic"
    visual: str = "real"
    image_model: str = ai_images.DEFAULT_IMAGE_MODEL
    video_model: str = ""
    images_dir: str = ""
    voice: str = "auto"
    subtitles: bool = True
    music: bool = True
    title_card: bool = True
    end_card: bool = True
    fps: int = 24
    title: str = ""
    end_text: str = "ధన్యవాదాలు 🙏"


@dataclass
class Card:
    bg: Image.Image
    overlay: Image.Image
    duration: float
    motion: int = 0
    source: str = "backdrop"
    clip_frames: list = field(default_factory=list)
    _clip_cache: dict = field(default_factory=dict)


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found. Run ./run.sh (Mac) or .\\run.bat (Windows) once - it installs ffmpeg.")
    return exe


def _probe_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        r = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True)
        try:
            return float(r.stdout.strip())
        except ValueError:
            pass
    return 0.0


def _run(cmd, log):
    log("$ " + " ".join(str(c) for c in cmd[:6]) + " ...")
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + (r.stderr or "")[-2000:])


def _scene_backgrounds(script, opts, bw, bh, work, log):
    visual = opts.visual if opts.visual in VISUALS else "real"
    photos = ai_images.photos_in(opts.images_dir or None)
    ai_ok, ai_detail = ai_images.available(opts.image_model)
    use_photos = visual in ("real", "photos") and bool(photos)
    use_ai = visual == "ai" or (visual == "real" and not use_photos and ai_ok)
    if visual == "photos" and not photos:
        raise RuntimeError("Visual = My photos, but no photos found. Put .jpg/.png "
                           "photos in the photos/ folder (scene order) or choose "
                           "Real motion / AI photoreal.")
    if visual == "ai" and not ai_ok:
        raise RuntimeError("Visual = AI photoreal, but " + ai_detail + ". "
                           "Or choose Real motion (photos/backdrop) instead.")
    if visual == "real":
        log("Visual: REAL motion (photorealistic, not cartoon) -- source: " +
            ("your photos" if use_photos else
             f"local AI photoreal images ({opts.image_model})" if use_ai else
             "photographic backdrop (no photos found, AI image packages not "
             "installed; add photos/ or run once with --ai for true photoreal scenes)"))
    generator = ai_images.PhotorealGenerator(opts.image_model) if use_ai else None
    bgs = []
    for i, scene in enumerate(script.scenes):
        if visual == "cartoon":
            bg = art.render_scene(bw, bh, opts.style, seed=i + 1, visual_hint=scene.visual)
            bgs.append((bg, "cartoon (chosen)"))
        elif use_photos:
            p = photos[i % len(photos)]
            bgs.append((photo.cover_crop(Image.open(p), bw, bh), f"photo {p.name}"))
            log(f"Scene {i+1}: photo {p.name}")
        elif use_ai:
            prompt = ai_images.build_prompt(scene.visual, scene.narration, opts.style)
            out = work / f"ai-scene-{i:03d}.png"
            try:
                generator.generate(prompt, out, bw, bh, seed=1000 + i, log=log)
                bgs.append((photo.cover_crop(Image.open(out), bw, bh), "AI photoreal"))
            except Exception as exc:
                log(f"Scene {i+1}: AI image failed ({exc}); photographic backdrop instead")
                bgs.append((photo.render_backdrop(bw, bh, opts.style, i + 1,
                                                  scene.visual, scene.narration), "backdrop"))
        else:
            bgs.append((photo.render_backdrop(bw, bh, opts.style, i + 1,
                                              scene.visual, scene.narration), "backdrop"))
    return bgs


def _clip_frames(opts, scene, dur, w, h, work, idx, log):
    if not opts.video_model or opts.visual == "cartoon":
        return []
    clip = work / f"clip-{idx:03d}.mp4"
    try:
        prompt = ai_images.build_prompt(scene.visual, scene.narration, opts.style)
        ai_images.generate_clip(opts.video_model, prompt, clip, dur, w, h, log=log)
        frames_dir = work / f"clip-{idx:03d}-frames"; frames_dir.mkdir(exist_ok=True)
        _run([_ffmpeg(), "-y", "-i", str(clip), "-vf", f"fps={opts.fps}",
              str(frames_dir / "f%04d.jpg")], log)
        frames = sorted(frames_dir.glob("f*.jpg"))
        if frames:
            log(f"Scene {idx+1}: AI video clip ({len(frames)} frames)")
            return frames
    except Exception as exc:
        log(f"Scene {idx+1}: AI video unavailable ({exc}); "
            "photoreal still + cinematic camera motion instead")
    return []


def make_video(script_path, out_mp4, opts: Options, log=lambda m: None) -> dict:
    script: Script = parse_script(script_path)
    title = opts.title or script.title
    provider = tts.pick(opts.voice)
    log(f"Title: {title} | scenes: {len(script.scenes)} | voice: {provider} | "
        f"target: {opts.duration:.0f}s | aspect {opts.aspect} | "
        f"visual {opts.visual} | mood {opts.style}")
    w, h = ASPECTS.get(opts.aspect, ASPECTS["16:9"])
    if opts.quality == "1080":
        w, h = int(w * 1.5) // 2 * 2, int(h * 1.5) // 2 * 2
    bw, bh = int(w * OVERSCAN) // 2 * 2, int(h * OVERSCAN) // 2 * 2
    title_s = 3.0 if opts.title_card else 0.0
    end_s = 2.5 if opts.end_card else 0.0
    durations = allocate_durations(script.scenes, opts.duration, title_s, end_s)
    out_mp4 = Path(out_mp4); out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="telugu-video-",
                                     ignore_cleanup_errors=True) as td:
        work = Path(td)
        scene_audio = []
        if provider != "none":
            for i, (scene, dur) in enumerate(zip(script.scenes, durations)):
                wav = work / f"voice-{i:03d}.wav"
                est = max(1.0, len(scene.narration) / 13.0)
                rate = max(0.75, min(1.45, est / max(1.0, dur * 0.92)))
                tts.synthesize(provider, scene.narration, wav, rate=rate)
                actual = _probe_duration(wav)
                if actual > dur:
                    durations[i] = actual + 0.4
                    log(f"Scene {i+1}: narration {actual:.1f}s > slot, scene extended")
                scene_audio.append(wav)
                log(f"Scene {i+1}/{len(script.scenes)} voice done ({actual:.1f}s)")
        total = title_s + sum(durations) + end_s
        backgrounds = _scene_backgrounds(script, opts, bw, bh, work, log)
        sources = sorted({s.split()[0] for _bg, s in backgrounds})

        def overlay(title_t="", subtitle="", big=False, footer=""):
            if opts.visual == "cartoon":
                return art.render_text_overlay(w, h, opts.style, title=title_t,
                                               subtitle=subtitle, big=big, footer=footer)
            return photo.cinematic_overlay(w, h, title=title_t, subtitle=subtitle,
                                           big=big, footer=footer)

        def card_bg(seed):
            if opts.visual == "cartoon":
                return art.render_scene(bw, bh, opts.style, seed=seed)
            return photo.render_backdrop(bw, bh, opts.style, seed=seed, narration=title)

        cards = []
        if opts.title_card:
            cards.append(Card(card_bg(0), overlay(title_t=title, big=True,
                                                  footer="తెలుగు వీడియో"),
                              title_s, motion=0, source="title"))
        for i, scene in enumerate(script.scenes):
            bg, source = backgrounds[i]
            frames = _clip_frames(opts, scene, durations[i], w, h, work, i, log)
            cards.append(Card(bg, overlay(title_t=scene.title,
                                          subtitle=scene.subtitle if opts.subtitles else ""),
                              durations[i], motion=i % 5, source=source,
                              clip_frames=frames))
        if opts.end_card:
            cards.append(Card(card_bg(99), overlay(title_t=opts.end_text, big=True,
                                                   footer=title),
                              end_s, motion=1, source="end"))
        audio_wav = work / "audio.wav"
        _build_audio(work, scene_audio, durations, title_s, end_s, total,
                     opts.music, audio_wav, log)
        _render_frames(cards, audio_wav, out_mp4, w, h, opts.fps, total, log)
    actual_total = _probe_duration(out_mp4)
    result = {"title": title, "scenes": len(script.scenes), "voice": provider,
              "visual": opts.visual, "visual_source": ", ".join(sources),
              "target_seconds": opts.duration, "actual_seconds": round(actual_total, 1),
              "aspect": opts.aspect, "size": f"{w}x{h}", "output": str(out_mp4)}
    log("Done: " + json.dumps(result, ensure_ascii=False))
    return result


def _build_audio(work, scene_audio, durations, title_s, end_s, total, with_music, out_wav, log):
    ffmpeg = _ffmpeg()
    parts = []
    if title_s:
        parts.append((None, title_s))
    for wav, dur in zip(scene_audio or [None] * len(durations), durations):
        parts.append((wav, dur))
    if end_s:
        parts.append((None, end_s))
    seg_files = []
    for i, (wav, dur) in enumerate(parts):
        seg = work / f"aseg-{i:03d}.wav"
        if wav is None:
            _run([ffmpeg, "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                  "-t", f"{dur:.3f}", str(seg)], log)
        else:
            _run([ffmpeg, "-y", "-i", str(wav), "-af", f"apad,atrim=0:{dur:.3f}",
                  "-ar", "44100", "-ac", "1", str(seg)], log)
        seg_files.append(seg)
    concat = work / "concat.txt"
    concat.write_text("\n".join(f"file '{p}'" for p in seg_files), encoding="utf-8")
    voice_track = work / "voice-track.wav"
    _run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
          "-ar", "44100", "-ac", "1", str(voice_track)], log)
    if with_music:
        drone = music.make_drone(work / "drone.wav", total)
        _run([ffmpeg, "-y", "-i", str(voice_track), "-i", str(drone),
              "-filter_complex",
              "[1:a]volume=0.35[m];[0:a][m]amix=inputs=2:duration=first:normalize=0",
              "-ar", "44100", "-ac", "1", str(out_wav)], log)
    else:
        shutil.copy(voice_track, out_wav)


def _smooth(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return p * p * (3 - 2 * p)


def _camera_frame(card: Card, p: float, w: int, h: int) -> Image.Image:
    if card.clip_frames:
        idx = min(len(card.clip_frames) - 1, int(p * len(card.clip_frames)))
        if idx not in card._clip_cache:
            card._clip_cache = {idx: photo.cover_crop(
                Image.open(card.clip_frames[idx]), w, h)}
        return card._clip_cache[idx].copy()
    bg = card.bg
    e = _smooth(p)
    if card.motion == 0:
        frac, cx, cy = 0.92 - 0.14 * e, 0.50 + 0.03 * e, 0.52 - 0.03 * e
    elif card.motion == 1:
        frac, cx, cy = 0.78 + 0.14 * e, 0.50, 0.50
    elif card.motion == 2:
        frac, cx, cy = 0.84, 0.42 + 0.16 * e, 0.52
    elif card.motion == 3:
        frac, cx, cy = 0.84, 0.58 - 0.16 * e, 0.48
    else:
        frac, cx, cy = 0.90 - 0.08 * e, 0.50, 0.58 - 0.14 * e
    vw, vh = int(bg.width * frac), int(bg.height * frac)
    x = int(min(max(cx * bg.width - vw / 2, 0), bg.width - vw))
    y = int(min(max(cy * bg.height - vh / 2, 0), bg.height - vh))
    return bg.crop((x, y, x + vw, y + vh)).resize((w, h), Image.LANCZOS)


def _render_frames(cards, audio_wav, out_mp4, w, h, fps, total, log):
    ffmpeg = _ffmpeg()
    fade = 0.6
    starts, acc = [], 0.0
    for c in cards:
        starts.append(acc); acc += c.duration
    mist = photo.mist_layer(int(w * 1.3), h, seed=5)
    grains = photo.grain_tiles(w, h)
    sprite = photo.bokeh_sprite()
    rng = random.Random(42)
    particles = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.008, 0.03),
                  rng.uniform(10, 42), rng.uniform(0, 6.28)) for _ in range(34)]
    vig = Image.new("L", (w, h), 0)
    ImageDraw.Draw(vig).ellipse([-w * 0.28, -h * 0.28, w * 1.28, h * 1.28], fill=255)
    vig = vig.filter(ImageFilter.GaussianBlur(min(w, h) // 5))
    vignette = Image.merge("RGBA", (Image.new("L", (w, h), 0),) * 3 +
                           (vig.point(lambda v: (255 - v) * 110 // 255),))

    def frame_at(t: float, frame_no: int) -> Image.Image:
        idx = max(i for i, s in enumerate(starts) if s <= t + 1e-9)
        card = cards[idx]
        p = (t - starts[idx]) / max(0.01, card.duration)
        img = _camera_frame(card, p, w, h).convert("RGBA")
        mx = int((mist.width - w) * (0.5 + 0.5 * math.sin(t * 0.11 + idx)))
        img.alpha_composite(mist.crop((mx, 0, mx + w, h)))
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        for px, py, speed, size, phase in particles:
            yy = ((py - t * speed) % 1.0) * h
            xx = (px + 0.012 * math.sin(t * 0.7 + phase)) * w
            s = max(6, int(size * (w / 1280)))
            alpha = int(26 + 40 * (0.5 + 0.5 * math.sin(t * 1.3 + phase)))
            sp = sprite.resize((s, s))
            sp.putalpha(sp.getchannel("A").point(lambda v, a=alpha: v * a // 255))
            layer.alpha_composite(sp, (int(xx - s / 2), int(yy - s / 2)))
        img.alpha_composite(layer)
        img.alpha_composite(vignette)
        img.alpha_composite(grains[frame_no % len(grains)])
        img.alpha_composite(card.overlay)
        remain = starts[idx] + card.duration - t
        if idx + 1 < len(cards) and remain < fade:
            nxt = cards[idx + 1]
            np_ = (t + fade - remain - starts[idx + 1]) / max(0.01, nxt.duration)
            nxt_img = _camera_frame(nxt, max(0.0, np_), w, h).convert("RGBA")
            nxt_img.alpha_composite(nxt.overlay)
            img = Image.blend(img, nxt_img, 1 - remain / fade)
        return img.convert("RGB")

    n_frames = max(1, int(round(total * fps)))
    cmd = [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-i", str(audio_wav), "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
           "-t", f"{total:.3f}", "-movflags", "+faststart", str(out_mp4)]
    log(f"Rendering {n_frames} frames ({fps} fps, cinematic camera motion)…")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for f in range(n_frames):
            proc.stdin.write(frame_at(f / fps, f).tobytes())
            if f and f % (fps * 10) == 0:
                log(f"  {f // fps}s / {total:.0f}s rendered")
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed:\n" + err[-2000:])
