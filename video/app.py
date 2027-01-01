"""Telugu .docx script -> REAL motion video (local AI text-to-video).

Build 2027-01-01.67-video-resume-honesty. Default and only visual path is a local
photoreal AI video model (Wan2.2 TI2V-5B via diffusers). There is NO
cartoon, illustration, procedural backdrop or still-image fallback: if the
AI video model cannot run, the job stops with a clear error instead of
producing a fake-looking video.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, uuid, zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BUILD = "2027-01-01.67-video-resume-honesty"
# Checkpoint format: .66 changed the shot plan/presets, so its checkpoint
# key ("v66-video-speed" in checkpoint_dir) deliberately does NOT match
# pre-.66 checkpoints - old clips must never be mixed into a new-plan video.
# .67 keeps the SAME v66 key, so a .66/.67 checkpoint truly resumes/reuses.
# A pre-.66 checkpoint is therefore NOT resumable as-is: Previous videos
# must say so honestly and start fresh through the preview-one-shot gate,
# never launch a full generation claiming done scenes are reused (.67 fix).
CHECKPOINT_FORMAT = "v66-video-speed"
CURRENT_CHECKPOINT_BUILDS = {"2027-01-01.66-video-speed", BUILD}

def is_current_checkpoint(meta) -> bool:
    """True only for checkpoints written in the current (v66) format."""
    meta = meta or {}
    return (meta.get("build") in CURRENT_CHECKPOINT_BUILDS
            or meta.get("checkpoint_format") == CHECKPOINT_FORMAT)
# Selectable local video models. Honest Mac feasibility (M2 Max 64 GB):
# Wan 1.3B is the practical default; Wan 14B is the closest local quality
# step toward the Muse benchmark but roughly 5-10x slower per shot (fits
# 64 GB unified memory in bf16, download tens of GB, test 30s first, a
# 120s video is an overnight job). LTX is much faster but motion is
# floatier/less realistic. CogVideoX-5B sits between, native 8fps.
VIDEO_MODELS = {
    "wan2.2-5b": {"id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "pipeline": "WanPipeline",
                 "fps": 24, "max_frames": 121, "guidance": 5.0, "vae_fp32": True,
                 "label": "Wan 2.2 TI2V-5B \u2014 RECOMMENDED default: 720p/24fps realistic motion, fits M2 Max 64GB"},
    "wan-14b": {"id": "Wan-AI/Wan2.1-T2V-14B-Diffusers", "pipeline": "WanPipeline",
                "fps": 16, "max_frames": 81, "guidance": 6.0,
                "label": "Wan 2.1 14B \u2014 best local quality, very slow (preview shot first; full = overnight)"},
    "wan-1.3b": {"id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "pipeline": "WanPipeline",
                 "fps": 16, "max_frames": 81, "guidance": 6.0,
                 "label": "Wan 2.1 1.3B \u2014 DRAFT only, too weak for realistic final video"},
    "ltx": {"id": "Lightricks/LTX-Video", "pipeline": "LTXPipeline",
            "fps": 24, "max_frames": 97, "guidance": 3.0,
            "label": "LTX-Video \u2014 fastest, motion less realistic"},
    "cogvideox-5b": {"id": "THUDM/CogVideoX-5b", "pipeline": "CogVideoXPipeline",
                     "fps": 8, "max_frames": 49, "guidance": 6.0,
                     "label": "CogVideoX-5B \u2014 good quality, slow, 8fps native"},
}
DEFAULT_MODEL_KEY = "wan2.2-5b"
DEFAULT_MODEL = VIDEO_MODELS[DEFAULT_MODEL_KEY]["id"]

def resolve_model(model):
    """Accept a VIDEO_MODELS key or a raw Hugging Face id."""
    if model in VIDEO_MODELS:
        return VIDEO_MODELS[model]["id"], VIDEO_MODELS[model]
    for cfg in VIDEO_MODELS.values():
        if cfg["id"] == model:
            return model, cfg
    return model, {"pipeline": "WanPipeline", "fps": 24, "max_frames": 121, "guidance": 5.0}
ROOT = Path(__file__).resolve().parents[1]
# .63 benchmark alignment (Muse sample): vertical 9:16, one consistent
# seeker character, dark indigo + gold cosmic temple world, symbolic story
# shots, calm narration. Landscape remains selectable.
ASPECTS = {"9:16": (576, 1024), "16:9": (1024, 576), "1:1": (768, 768), "4:5": (720, 900)}
DEFAULT_ASPECT = "9:16"
CHARACTER_BIBLE = ("the same lone Indian seeker in every shot: dark indigo robe, hair in a topknot, "
                   "seen mostly from behind or in silhouette, a warm golden light glowing at the heart centre")
WORLD_BIBLE = ("vast ancient cosmic temple hall at night, deep indigo and gold palette, "
               "glowing arched doorway, reflective dark water floor, stars and soft golden mist")
NARRATION_WPM = 115  # calm Telugu narration; never squeezed to fit a short target
SAY_RATE = 135       # macOS say words/min (default ~175 is far too fast)
# Speed/quality presets. Old .55/.56 always used Quality-size settings
# (832x480, 81 frames, 50 steps) for every scene: on an M2 Max a 60s/2-scene
# video ran >1h. Balanced is the new default: ~1/7 the diffusion work
# (20 steps x 640x360 x 49 frames) and the clip is upscaled on render.
# Fast is ~1/25. Quality keeps the old settings, explicitly chosen only.
PRESETS = {
    # .66 recalibrated from Sarat's measured run: old Balanced (20 shots x
    # 32 steps x 97 frames x 432x768 on Wan2.2-5B) took 7+ hours for 2 min.
    # New Balanced is ~1/12 that diffusion work; estimates below are honest.
    "fast": {"label": "Fast", "steps": 14, "frames": 41,
             "scale": 0.5, "guidance": 5.0, "crf": 20, "shot_seconds": 12.0,
             "x264": "veryfast",
             "note": "14 steps, 288x512, 41 frames, 10 shots/2min; ~15-25 min for 2 min"},
    "balanced": {"label": "Balanced (default)", "steps": 20, "frames": 49,
                 "scale": 0.5, "guidance": 5.5, "crf": 18, "shot_seconds": 10.0,
                 "x264": "faster",
                 "note": "20 steps, 288x512 upscaled, 49 frames, 12 shots/2min; ~35-60 min for 2 min"},
    "quality": {"label": "Quality (slow)", "steps": 32, "frames": 81,
                "scale": 0.75, "guidance": 6.0, "crf": 16, "shot_seconds": 8.0,
                "x264": "medium",
                "note": "32 steps, 432x768, 81 frames, 15 shots/2min; ~4-5 hours for 2 min"},
}
DEFAULT_PRESET = "balanced"

def preset_dims(aspect, preset):
    w, h = ASPECTS.get(aspect, ASPECTS[DEFAULT_ASPECT])
    scale = PRESETS[preset]["scale"]
    # Wan needs multiples of 16.
    return max(256, int(w * scale) // 16 * 16), max(256, int(h * scale) // 16 * 16)

def checkpoint_dir(script_path, duration, aspect, preset, model, subtitles):
    """Stable per-script+settings folder: stop/resume reuses finished scenes.

    Keyed by script bytes + every setting that changes a scene clip, so
    re-uploading the same .docx with the same options resumes, while any
    changed option starts its own checkpoints instead of mixing clips.
    """
    h = hashlib.sha256()
    h.update(Path(script_path).read_bytes())
    # Key literal stays "v66-video-speed" in .67 so .66 checkpoints reuse.
    h.update(json.dumps([CHECKPOINT_FORMAT, round(float(duration), 3), aspect, preset, model,
                         bool(subtitles)], sort_keys=True).encode())
    return ROOT / "web-data" / "video-checkpoints" / h.hexdigest()[:20]

KEYWORDS = {
    "ఆలయం": "ancient South Indian Hindu temple, carved stone gopuram",
    "నది": "wide calm river", "గ్రామం": "small Indian village, tiled-roof houses",
    "సూర్యోదయం": "sunrise, golden light through mist", "రాత్రి": "night under stars",
    "దీపం": "clay oil lamp flame, real flickering fire and smoke",
    "అమ్మమ్మ": "elderly Indian grandmother in a cotton saree",
    "అమ్మాయి": "young Indian girl in traditional dress", "పిల్లలు": "Indian children",
    "ఋషి": "Hindu sage with rudraksha mala", "కృష్ణుడు": "Lord Krishna with peacock feather",
    "వర్షం": "monsoon rain", "పక్షులు": "birds flying", "పూలు": "marigold flowers",
    "అడవి": "dense green forest", "కొండ": "green hills", "పొలం": "green paddy fields",
    "శివుడు": "Lord Shiva in a stone temple sanctum, sacred ash, rudraksha, oil lamps",
    "విష్ణువు": "Lord Vishnu shrine in a South Indian temple, conch and chakra motifs",
    "దేవి": "Hindu goddess shrine, turmeric, kumkum, marigold garlands and lamps",
    "గణపతి": "Lord Ganesha shrine in a temple, modak offering and oil lamps",
    "హనుమంతుడు": "Lord Hanuman shrine, sindoor, lamps and temple bells",
    "ధ్యానం": "a devotee meditating with closed eyes, calm natural breathing",
    "ప్రార్థన": "devotees praying with folded hands before a temple shrine",
    "యజ్ఞం": "Vedic fire ritual, real flames, smoke, ghee ladle and priests in dhoti",
    "గంగా": "holy river ghat at dawn, mist over moving water, boats and lamps",
    "సముద్రం": "ocean waves moving naturally on a rocky shore",
    "చంద్రుడు": "full moon over a quiet Indian landscape, soft silver light",
    "ఆత్మ": "a lone devotee in serene contemplation, warm divine light, peaceful expression",
    "జ్ఞానం": "an elderly guru teaching a disciple under a banyan tree, ancient palm-leaf manuscripts",
    "గురువు": "elderly Indian guru in simple robes teaching disciples",
    "శిష్యుడు": "young disciple listening respectfully to a guru",
    "బాలకుడు": "young Indian boy in traditional clothing walking naturally",
    "రాజు": "ancient Indian king in royal silk attire in a palace courtyard",
    "తాడు": "a coiled rope on wet stone slowly revealed by golden light, symbol of illusion",
    "పాము": "a cobra rising from coiled rope in dim temple light, symbol of mistaken identity",
    "అద్దం": "the seeker seeing a clear reflection in still dark water",
    "ప్రతిబింబం": "a rippling reflection of the seeker in dark water under stars",
    "ఋతువులు": "seasons changing around the still seeker, leaves, snow and blossom drifting past",
    "కమలం": "the seeker meditating on a glowing lotus on reflective water",
    "వెలుగు": "radiant golden light expanding from the seeker heart into darkness",
    "శరీరం": "the seeker silhouette standing still while golden light moves within",
    "మనస్సు": "thoughts as drifting golden leaves and mist around the still seeker",
    "కల": "dreamlike cosmic temple dissolving into stars around the seeker",
    "చైతన్యం": "pure golden consciousness light radiating in a dark cosmic hall",
    "యుద్ధం": "ancient Indian battlefield in the distance, dust, banners and horses moving",
}
CONTEXT_ACTIONS = {
    "చనిపోయి": "the seeker body lying still while golden light rises from it",
    "ఎక్కడికి": "the seeker looking toward a distant glowing doorway, searching",
    "ఆలోచనలు": "thoughts drifting like golden leaves around the still seeker",
    "చక్రం": "a vast golden wheel of light turning slowly above the seeker",
    "బంధం": "golden threads of light loosening and falling away from the seeker",
    "విముక్తి": "the seeker rising free into radiant golden light",
    "నేను కాదు": "the seeker stepping away from his own shadow on the water",
    "చూసేవాడు": "a calm witness figure watching seasons pass, unmoving",
    "మారినా": "leaves, snow and blossom changing around the unmoving seeker",
    "ఒక్కడే": "one single seeker alone in the vast cosmic hall",
}
CAMERA_MOVES = [
    "slow cinematic push-in", "gentle tracking shot from left to right",
    "slow crane-down reveal", "smooth arc shot around the subject",
    "slow pull-back revealing the full scene", "steady handheld documentary shot",
]
SUFFIX = (", photorealistic cinematic real motion, vertical composition, deep indigo and gold "
          "colour grading, volumetric golden light, reflective water, real cloth, fire, smoke and "
          "water physics, smooth slow continuous movement, 24fps, no text, no watermark")
NEGATIVE = ("cartoon, animation, anime, illustration, painting, drawing, CGI, 3d render, "
            "video game, plastic skin, waxy faces, deformed hands, extra fingers, missing fingers, "
            "distorted face, morphing, flickering, jitter, frozen frame, slideshow, still image, "
            "text, subtitles, watermark, logo, blurry, low resolution, oversaturated")


def fmt_duration(seconds):
    if seconds is None:
        return "estimating…"
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def model_cache_bytes(model: str) -> int:
    """Bytes already downloaded for the model in the Hugging Face cache."""
    folder = "models--" + model.replace("/", "--")
    roots = []
    for env in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(env):
            roots.append(Path(os.environ[env]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots += [Path.home() / ".cache" / "huggingface" / "hub",
              Path(os.environ.get("LOCALAPPDATA", "")) / "huggingface" / "hub"]
    total = 0
    seen = set()
    for root in roots:
        target = root / folder
        if not target.exists() or str(target) in seen:
            continue
        seen.add(str(target))
        for dirpath, _dirs, files in os.walk(target):
            for name in files:
                try:
                    total += (Path(dirpath) / name).stat().st_size
                except OSError:
                    pass
    return total


class Progress:
    """Live progress: percent, stage, scene x/y, elapsed, ETA, heartbeat.

    A heartbeat thread re-emits a snapshot every few seconds even while a
    blocking call (model download/load, one diffusion scene, ffmpeg) runs,
    so the Web UI and log never sit silent and unclear.
    """
    def __init__(self, log, emit=None, heartbeat_seconds=5.0, log_seconds=15.0):
        self.log = log
        self.emit = emit
        self.heartbeat_seconds = heartbeat_seconds
        self.log_seconds = log_seconds
        self.started = time.monotonic()
        self.percent = 0.0
        self.stage = "Starting"
        self.detail = ""
        self.scene = 0
        self.scenes = 0
        self.eta_seconds = None
        self.model = ""
        self.step = 0; self.steps = 0; self.speed = ""
        self.scenes_done = 0; self.reused = 0
        self.preset = ""; self.device = ""; self.log_file = ""
        self.scene_states = []; self.previews = []
        self.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._last_log = 0.0

    def snapshot(self):
        with self._lock:
            elapsed = time.monotonic() - self.started
            return {
                "percent": round(max(0.0, min(100.0, self.percent)), 1),
                "stage": self.stage, "detail": self.detail,
                "scene": self.scene, "scenes": self.scenes,
                "elapsed_seconds": round(elapsed, 1),
                "elapsed": fmt_duration(elapsed),
                "eta_seconds": (None if self.eta_seconds is None
                                else round(max(0.0, self.eta_seconds), 1)),
                "eta": fmt_duration(self.eta_seconds),
                "step": self.step, "steps": self.steps, "speed": self.speed,
                "scenes_done": self.scenes_done,
                "scenes_remaining": max(0, self.scenes - self.scenes_done),
                "reused": self.reused, "preset": self.preset,
                "model": self.model, "device": self.device,
                "log_file": self.log_file, "started_at": self.started_at,
                "scene_states": [dict(x) for x in self.scene_states],
                "previews": list(self.previews),
                "heartbeat_at": time.time(),
            }

    def line(self, snap=None):
        snap = snap or self.snapshot()
        scene = f" · scene {snap['scene']}/{snap['scenes']}" if snap["scenes"] else ""
        step = f" · step {snap['step']}/{snap['steps']}" if snap.get("steps") else ""
        speed = f" · {snap['speed']}" if snap.get("speed") else ""
        detail = f" · {snap['detail']}" if snap["detail"] else ""
        return (f"Progress {snap['percent']:.0f}% · {snap['stage']}{scene}{step}{speed}{detail} "
                f"· done {snap.get('scenes_done',0)}/{snap['scenes']} "
                f"· elapsed {snap['elapsed']} · ETA {snap['eta']}")

    def _publish(self, message=None, force_log=False):
        snap = self.snapshot()
        if self.emit:
            self.emit(snap)
        now = time.monotonic()
        if message or force_log or now - self._last_log >= self.log_seconds:
            self._last_log = now
            self.log(message or self.line(snap))
        return snap

    def update(self, percent=None, stage=None, detail=None, scene=None,
               scenes=None, eta_seconds="keep", message=None, force_log=False,
               step=None, steps=None, speed=None, scenes_done=None, reused=None,
               preset=None, device=None, log_file=None, scene_states=None, previews=None):
        with self._lock:
            if percent is not None:
                self.percent = max(self.percent, float(percent))
            if stage is not None:
                self.stage = stage
            if detail is not None:
                self.detail = detail
            if scene is not None:
                self.scene = scene
            if scenes is not None:
                self.scenes = scenes
            if eta_seconds != "keep":
                self.eta_seconds = eta_seconds
            for _k, _v in dict(step=step, steps=steps, speed=speed,
                               scenes_done=scenes_done, reused=reused, preset=preset,
                               device=device, log_file=log_file,
                               scene_states=scene_states, previews=previews).items():
                if _v is not None:
                    setattr(self, _k, _v)
        if step is not None and steps and (step == 1 or step % 5 == 0 or step == steps):
            force_log = True  # detailed log records diffusion milestones
        return self._publish(message=message, force_log=force_log)

    def _heartbeat(self):
        while not self._stop.wait(self.heartbeat_seconds):
            detail = self.detail
            if self.stage.startswith(("Downloading", "Loading")) and self.model:
                size = model_cache_bytes(self.model)
                if size:
                    detail = f"model cache {size / 1e9:.2f} GB downloaded so far"
                    with self._lock:
                        self.detail = detail
            # ETA counts down between measured updates, never below zero.
            with self._lock:
                if self.eta_seconds is not None:
                    self.eta_seconds = max(0.0, self.eta_seconds - self.heartbeat_seconds)
            self._publish()

    def __enter__(self):
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        return False


@dataclass
class Scene:
    title: str
    visual: str
    narration: str


def clean_narration(text: str) -> str:
    """Strip script timing/heading markers so they are never spoken or
    subtitled (the .62 video literally subtitled '1:35-2:00 ...')."""
    text = re.sub(r"\[?\b\d{1,2}:\d{2}\s*[-\u2013]\s*\d{1,2}:\d{2}\b\]?", " ", text or "")
    text = re.sub(r"^\s*(?:దృశ్యం|scene)\s*\d+\s*[:\-.]?\s*", "", text, flags=re.I)
    return " ".join(text.split())

def natural_narration_seconds(text: str) -> float:
    """Seconds this text needs at a calm pace, incl. sentence pauses."""
    text = clean_narration(text)
    words = len(text.split())
    pauses = len(re.findall(r"[.!?।]", text)) * 0.45
    return words / (NARRATION_WPM / 60.0) + pauses

def parse_script(path: str | Path) -> tuple[str, list[Scene]]:
    path = Path(path)
    paras: list[tuple[str, str]] = []  # (style, text)
    if path.suffix.lower() == ".docx":
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        with zipfile.ZipFile(path) as z:
            root = ET.fromstring(z.read("word/document.xml"))
        for p in root.iter(f"{{{ns['w']}}}p"):
            style_el = p.find(".//w:pStyle", ns)
            style = style_el.get(f"{{{ns['w']}}}val", "") if style_el is not None else ""
            text = "".join(t.text or "" for t in p.iter(f"{{{ns['w']}}}t")).strip()
            paras.append((style, text))
    else:
        paras = [("", line.strip()) for line in path.read_text(encoding="utf-8").splitlines()]
    title, scenes, cur = "", [], None
    for style, text in paras:
        if not text:
            cur = None
            continue
        if style.lower().startswith("heading1") or style == "Title":
            title = title or text
            continue
        m = re.match(r"^\[(?:దృశ్య వివరణ|దృశ్యం|visual)\s*[:\-]\s*(.+?)\]$", text, re.I)
        if style.lower().startswith("heading2") or re.match(r"^(దృశ్యం|scene)\s*\d+", text, re.I):
            cur = Scene(title=text, visual="", narration="")
            scenes.append(cur)
            continue
        if cur is None:
            cur = Scene(title="", visual="", narration="")
            scenes.append(cur)
        if m:
            cur.visual = m.group(1).strip()
        else:
            cur.narration = clean_narration(cur.narration + " " + text)
    scenes = [s for s in scenes if s.narration or s.visual]
    if not scenes:
        raise ValueError("No scenes found in the script. Add Telugu paragraphs to the .docx.")
    return title or path.stem, scenes


def build_prompt(scene: Scene, scene_index: int = 1, planned: dict | None = None) -> str:
    """One clear action per shot (Wan prompt style), never keyword soup.

    .63 audit: character+world+up to 7 keyword fragments+camera+suffix in
    every shot confused the model and erased the narration context. Now a
    planned shot (local-LLM scene plan) wins; fallback picks the single
    most specific context action, else one keyword, else the seeker walk."""
    if planned and planned.get("prompt_en"):
        return planned["prompt_en"].strip().rstrip(".") + SUFFIX
    text = f"{scene.visual} {scene.narration}"
    if scene.visual and sum(c.isascii() and c.isalpha() for c in scene.visual) >= 8:
        action = scene.visual.strip()
    else:
        action = next((en for te, en in CONTEXT_ACTIONS.items() if te in text), None) \
            or next((en for te, en in KEYWORDS.items() if te in text), None) \
            or "walking slowly toward a glowing arched doorway"
    camera = CAMERA_MOVES[(max(1, scene_index) - 1) % len(CAMERA_MOVES)]
    return (f"{CHARACTER_BIBLE}, {action}, {WORLD_BIBLE}, {camera}, "
            f"natural continuous body movement, cloth and mist moving gently" + SUFFIX)


# ---- Context scene planning via local LLM (Ollama, fully local) ----
PLANNER_MODELS = ("gemma4:31b", "gemma4:26b", "qwen3:32b-q4_K_M")

def _ollama_plan(shots, durations, log):
    """Ask the installed local LLM for one visual action per shot.
    Returns list[dict] or None (caller falls back, logged). No cloud."""
    import urllib.request, urllib.error
    listing = "\n".join(f"Shot {i+1} ({durations[i]:.0f}s) narration: {sc.narration}"
                         for i, sc in enumerate(shots))
    prompt = (
        "You are a film director planning a photorealistic vertical short video "
        "from a Telugu narration script. For EACH shot write ONE clear visual "
        "action that literally shows what that shot's narration means (symbolic "
        "where the narration is abstract), keeping ONE consistent main character "
        "and world across all shots. No text in frame. Reply ONLY with JSON: "
        '{"character":"...","world":"...","shots":[{"action":"...","setting":"...",'
        '"camera":"...","prompt_en":"one English text-to-video prompt sentence: '
        'character, single action, setting, camera movement, lighting"}]} '
        f"with exactly {len(shots)} shots.\n\n{listing}")
    for model in PLANNER_MODELS:
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=json.dumps({"model": model, "stream": False, "think": False,
                                 "format": "json",
                                 "messages": [{"role": "user", "content": prompt}],
                                 "options": {"temperature": 0.4, "num_ctx": 8192}}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                content = json.loads(r.read())["message"]["content"]
            data = json.loads(content)
            planned = data.get("shots") or []
            if len(planned) != len(shots) or not all(x.get("prompt_en") for x in planned):
                log(f"Scene planner ({model}) returned {len(planned)}/{len(shots)} usable shots; trying fallback")
                continue
            character = (data.get("character") or CHARACTER_BIBLE).strip()
            world = (data.get("world") or WORLD_BIBLE).strip()
            for x in planned:  # enforce consistency even if LLM drifts
                if character[:40].lower() not in x["prompt_en"].lower():
                    x["prompt_en"] = f"{character}, {x['prompt_en']}"
                x.setdefault("action", ""); x.setdefault("setting", world)
                x.setdefault("camera", "")
            log(f"Scene plan by local LLM {model}: {len(planned)} context-matched shots, "
                f"character: {character[:90]}")
            return planned
        except Exception as exc:
            log(f"Scene planner {model} unavailable ({type(exc).__name__}); "
                "keyword context planner will be used if no local LLM answers")
    return None

def plan_shots(shots, durations, log, use_llm=True):
    """Context plan per shot: local LLM first, deterministic fallback."""
    planned = _ollama_plan(shots, durations, log) if use_llm else None
    if planned:
        return planned, "local-llm"
    planned = []
    for i, sc in enumerate(shots):
        planned.append({"action": "", "setting": WORLD_BIBLE, "camera": "",
                        "prompt_en": build_prompt(sc, i + 1)[:-len(SUFFIX)]})
    log("Scene plan: keyword context planner (start Ollama with gemma4:31b "
        "for narration-matched scene planning)")
    return planned, "keyword"

def allocate(scenes: list[Scene], total: float) -> list[float]:
    weights = [max(20, len(s.narration)) for s in scenes]
    return [total * w / sum(weights) for w in weights]


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found. Run ./run.sh (Mac) or .\\run.bat (Windows) once.")
    return exe


def run(cmd, log, cwd=None):
    log("$ " + " ".join(str(c) for c in cmd[:5]) + " ...")
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                       cwd=str(cwd) if cwd else None)
    if r.returncode:
        raise RuntimeError("ffmpeg failed:\n" + (r.stderr or "")[-1500:])

def subtitles_filter(srt_name="subs.srt"):
    """Named filename= option (newer ffmpeg rejects positional filename:
    'No option name near .../subs.srt:force_style=...'). Caller runs ffmpeg
    with cwd=checkpoint folder and a bare filename, so no absolute path,
    drive colon, spaces or quotes ever enter the filter graph."""
    style = ("FontName=Noto Sans Telugu,FontSize=20,PrimaryColour=&HFFFFFF,"
             "Outline=2,Alignment=2,MarginV=28")
    return f"subtitles=filename={srt_name}:force_style='{style}'"


class VideoModel:
    """Local Wan text-to-video. Raises clearly; never falls back to cartoon/still."""
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model, self.cfg = resolve_model(model)
        self.pipe = None

    def load(self, log, progress=None, preset=DEFAULT_PRESET):
        if self.pipe is not None:
            return self.pipe
        try:
            import torch
            import diffusers
            pipeline_cls = getattr(diffusers, self.cfg["pipeline"])
        except Exception as exc:
            raise RuntimeError(
                "Real AI video packages are not installed, so no video was made "
                "(no cartoon/backdrop fallback). Run ./run.sh on Mac or .\\run.bat "
                f"on Windows once - it installs torch + diffusers. Detail: {exc}")
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        cached = model_cache_bytes(self.model)
        stage = "Loading AI video model" if cached > 100_000_000 else "Downloading AI video model (first run, large, one time)"
        message = (f"{stage}: {self.model} on {device}. Keep the computer awake; "
                   "progress updates every few seconds below.")
        if progress:
            progress.model = self.model
            progress.update(percent=5, stage=stage, detail=f"on {device}", device=device,
                            eta_seconds=None, message=message, force_log=True)
        else:
            log(message)
        if self.cfg.get("vae_fp32"):
            from diffusers import AutoencoderKLWan
            vae = AutoencoderKLWan.from_pretrained(self.model, subfolder="vae",
                                                   torch_dtype=torch.float32)
            pipe = pipeline_cls.from_pretrained(self.model, vae=vae, torch_dtype=torch.bfloat16)
        else:
            pipe = pipeline_cls.from_pretrained(self.model, torch_dtype=torch.bfloat16)
        pipe = pipe.to(device)
        # CPU offload on MPS (64 GB M2 Max) forces constant CPU<->GPU copies
        # and was a major slowdown; keep the whole model resident there.
        if device != "mps":
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pass
        # VAE tiling is slow; only needed at Quality resolution.
        for fn in (("enable_vae_tiling", "enable_vae_slicing") if preset == "quality"
                   else ("enable_vae_slicing",)):
            try:
                getattr(pipe, fn)()
            except Exception:
                pass
        self.pipe = pipe
        if progress:
            progress.update(percent=22, stage="AI video model ready",
                            detail=f"on {device}", device=device, force_log=True)
        return pipe

    def clip(self, prompt: str, seconds: float, w: int, h: int, out: Path, seed: int, log,
             progress=None, scene_index=1, scene_total=1, percent_from=22.0, percent_to=90.0,
             preset=DEFAULT_PRESET):
        pipe = self.load(log, progress=progress, preset=preset)
        import torch
        from diffusers.utils import export_to_video
        cfg = PRESETS[preset]
        # Generate only the preset clip length (looped smoothly to the scene
        # length on render) instead of frames for the whole scene duration.
        frames = min(cfg["frames"], self.cfg.get("max_frames", cfg["frames"]))
        log(f"Scene {scene_index}/{scene_total}: generating real-motion clip "
            f"({preset}: {cfg['steps']} steps, guidance {cfg['guidance']}, {frames} frames, {w}x{h}, seed {seed})")
        log(f"Scene {scene_index} prompt: {prompt}")
        log(f"Scene {scene_index} negative prompt: {NEGATIVE}")
        gen_started = time.monotonic()
        if progress:
            progress.update(percent=percent_from, stage="Generating scene",
                            scene=scene_index, scenes=scene_total,
                            detail=f"{frames} frames, {w}x{h}", step=0,
                            steps=cfg["steps"], speed="measuring speed…", force_log=True)
        def on_step(_pipe, step, _timestep, callback_kwargs):
            # Diffusers reports diffusion steps; turn them into scene %.
            total_steps = max(1, getattr(on_step, "total", cfg["steps"]))
            frac = min(1.0, (step + 1) / total_steps)
            eta = None
            if frac > 0:
                scene_eta = (time.monotonic() - gen_started) * (1 - frac) / frac
                eta = scene_eta + max(0, scene_total - scene_index) * (
                    (time.monotonic() - gen_started) / frac)
            if progress:
                _elapsed = max(0.001, time.monotonic() - gen_started)
                _spm = (step + 1) / _elapsed * 60
                progress.update(
                    percent=percent_from + (percent_to - percent_from) * 0.9 * frac,
                    stage="Generating scene", scene=scene_index, scenes=scene_total,
                    detail=f"diffusion step {step + 1}/{total_steps}",
                    step=step + 1, steps=total_steps,
                    speed=f"{_spm:.1f} steps/min ({_elapsed/(step+1):.1f}s/step)",
                    eta_seconds=eta)
            return callback_kwargs
        on_step.total = cfg["steps"]
        kwargs = dict(prompt=prompt, negative_prompt=NEGATIVE, height=h, width=w,
                      num_frames=frames, num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"],
                      generator=torch.Generator(device=str(pipe.device)).manual_seed(seed))
        try:
            import inspect
            if "callback_on_step_end" in inspect.signature(pipe.__call__).parameters:
                kwargs["callback_on_step_end"] = on_step
        except Exception:
            pass
        try:
            result = pipe(**kwargs)
            export_to_video(result.frames[0], str(out), fps=self.cfg.get("fps", 16))
        finally:
            # Free per-shot activations/frames; a 5B model + retained frames
            # can OOM-kill the whole server on unified memory (.64 502).
            try: del result
            except Exception: pass
            gc.collect()
            try:
                if torch.backends.mps.is_available(): torch.mps.empty_cache()
            except Exception: pass
            try:
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            except Exception: pass
        return out


def srt_time(s: float) -> str:
    ms = int(round(s * 1000))
    return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}"


def extract_preview(video: Path, preview: Path, log) -> bool:
    """One preview frame per finished scene for the dashboard."""
    try:
        tmp = preview.with_suffix(".part.jpg")
        run([ffmpeg(), "-y", "-ss", "1", "-i", video, "-frames:v", "1",
             "-vf", "scale=480:-2", "-q:v", "3", tmp], log)
        if tmp.exists() and tmp.stat().st_size > 1000:
            tmp.replace(preview)
            return True
    except Exception as exc:
        log(f"Preview frame skipped for {video.name}: {exc}")
    return False


SHOT_VARIATIONS = [
    "wide vertical shot, the seeker small before the vast glowing archway",
    "medium shot from behind, golden heart light clearly visible",
    "symbolic detail shot of the object in the narration, seeker softly behind",
    "reflection shot in the dark water floor, ripples moving slowly",
    "side profile silhouette against stars and golden mist",
    "slow reveal as mist parts around the still seeker",
    "close shot of the glowing heart light and folded hands",
    "the seeker seated in meditation, light expanding outward",
]

def split_narration(text, parts):
    """Split narration into `parts` roughly equal word chunks (sentence-aware)."""
    text = " ".join((text or "").split())
    if parts <= 1 or not text:
        return [text] * max(1, parts)
    words = text.split(" ")
    chunks, start = [], 0
    for i in range(parts):
        end = len(words) if i == parts - 1 else max(start + 1, round(len(words) * (i + 1) / parts))
        # prefer ending at a sentence boundary near the target
        for j in range(end, min(len(words), end + 4)):
            if words[j - 1].endswith((".", "।", "?", "!")):
                end = j; break
        chunks.append(" ".join(words[start:end])); start = end
    return chunks

def split_shots(scenes, duration, preset):
    """Split script scenes into short shots (~5-6s each).

    The .61 bug: a 60s script with 2 scenes generated two 3-second clips and
    stream-looped each for 30s - a couple of frames looping. Now every shot
    gets its own generated clip, prompt variation, seed and framing, so a
    60s video has 10-12 different shots and nothing loops.
    Returns (shots, durations) where shots are Scene objects."""
    shot_len = PRESETS[preset]["shot_seconds"]
    scene_durs = allocate(scenes, duration)
    shots, durations = [], []
    for scene, sdur in zip(scenes, scene_durs):
        n = max(1, round(sdur / shot_len))
        chunks = split_narration(scene.narration, n)
        for k in range(n):
            shots.append(Scene(title=scene.title, visual=scene.visual,
                               narration=chunks[k] if k < len(chunks) else ""))
            durations.append(sdur / n)
    return shots, durations

def build_shot_prompt(scene, shot_index, planned=None):
    if planned and planned.get("prompt_en"):
        return build_prompt(scene, shot_index, planned)
    base = build_prompt(scene, shot_index)
    variation = SHOT_VARIATIONS[(shot_index - 1) % len(SHOT_VARIATIONS)]
    return base.replace(", photorealistic", f", {variation}, photorealistic", 1)

MODEL_SPEED_FACTOR = {"wan2.2-5b": 1.0, "wan-14b": 3.0, "wan-1.3b": 0.35,
                      "ltx": 0.25, "cogvideox-5b": 1.2}

def estimate_minutes(duration, preset, model=None):
    """Honest estimate calibrated to Sarat's measured .64/.65 run:
    120s Balanced (20 shots, 32 steps, 97 frames, 432x768, Wan2.2-5B)
    took 7+ hours = 420 min. Work scales with
    shots x steps x frames x pixels; plus ~0.5 min/shot overhead
    (VAE decode, render, narration)."""
    cfg = PRESETS[preset]
    w, h = preset_dims(DEFAULT_ASPECT, preset)
    shots = max(1, round(duration / cfg["shot_seconds"]))
    work = shots * cfg["steps"] * cfg["frames"] * w * h
    ref = 20 * 32 * 97 * 432 * 768
    factor = 1.0
    if model:
        key = model if model in MODEL_SPEED_FACTOR else next(
            (k for k, v in VIDEO_MODELS.items() if v["id"] == model), None)
        factor = MODEL_SPEED_FACTOR.get(key, 1.0)
    return shots, 420.0 * work / ref * factor + shots * 0.5

def render_filter(dur, clip_seconds, w, h, shot_index):
    """Filter graph stretching one generated clip to the shot length WITHOUT
    looping: smooth slow-motion (minterpolate) up to 2.2x, ping-pong
    (forward+reverse) beyond that, plus per-shot framing variety."""
    zoom = [1.0, 1.18, 1.32, 1.12][(shot_index - 1) % 4]
    sw, sh = int(w * zoom) // 2 * 2, int(h * zoom) // 2 * 2
    xoff = ["(iw-ow)/2", "0", "iw-ow", "(iw-ow)/2"][(shot_index - 1) % 4]
    yoff = ["(ih-oh)/2", "(ih-oh)/2", "0", "ih-oh"][(shot_index - 1) % 4]
    frame = (f"scale={sw}:{sh}:flags=lanczos:force_original_aspect_ratio=increase,"
             f"crop={w}:{h}:{xoff}:{yoff},unsharp=5:5:0.6:5:5:0.0,format=yuv420p")
    ratio = dur / max(0.1, clip_seconds)
    if ratio <= 1.05:
        return f"[0:v]trim=duration={dur:.3f},setpts=PTS-STARTPTS,fps=24,{frame}[v]"
    if ratio <= 2.2:
        return (f"[0:v]setpts={ratio:.4f}*PTS,minterpolate=fps=24:mi_mode=blend,"
                f"trim=duration={dur:.3f},setpts=PTS-STARTPTS,{frame}[v]")
    slow = ratio / 2.0
    return (f"[0:v]split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0,"
            f"setpts={slow:.4f}*PTS,minterpolate=fps=24:mi_mode=blend,"
            f"trim=duration={dur:.3f},setpts=PTS-STARTPTS,{frame}[v]")

def subtitle_cues(shots, durations, max_chars=44):
    """Short timed cues (never one giant 30s block)."""
    cues, t = [], 0.0
    for scene, dur in zip(shots, durations):
        words = clean_narration(scene.narration).split(" ") if scene.narration.strip() else []
        chunks, cur = [], ""
        for word in words:
            if cur and len(cur) + 1 + len(word) > max_chars:
                chunks.append(cur); cur = word
            else:
                cur = (cur + " " + word).strip()
        if cur:
            chunks.append(cur)
        if chunks:
            each = dur / len(chunks)
            for i, chunk in enumerate(chunks):
                cues.append((t + i * each, t + (i + 1) * each, chunk))
        t += dur
    return cues

def render_subtitle_png(text, w, h, out):
    """Burn-ready transparent subtitle card with bundled Noto Telugu font
    (Pillow+raqm shaping) - deterministic, unlike libass font lookup which
    silently produced no subtitles on Sarat's Mac."""
    from PIL import Image, ImageDraw, ImageFont
    font_path = ROOT / "src" / "telugu_book" / "fonts" / "NotoSansTelugu-Bold.ttf"
    size = max(18, int(h * 0.034))
    font = ImageFont.truetype(str(font_path), size)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    words, lines, cur = text.split(" "), [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if cur and draw.textlength(trial, font=font) > w * 0.86:
            lines.append(cur); cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    line_h = int(size * 1.35)
    box_h = line_h * len(lines) + 18
    y0 = h - box_h - int(h * 0.09)
    # Benchmark style: plain centred text with shadow, no subtitle box.
    pass
    for i, line in enumerate(lines):
        tw = draw.textlength(line, font=font)
        draw.text(((w - tw) / 2, y0 + 9 + i * line_h), line, font=font,
                  fill=(255, 255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0, 255))
    img.save(out)
    return out

def probe_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0

def synthesize_narration(text, out_wav, log, _part=False):
    """Telugu narration is REQUIRED - a silent/drone-only video is useless.
    Uses the book tool's local TTS (macOS say Telugu voice / Piper), plus
    Windows SAPI Telugu voice. Raises with setup steps if none exists."""
    text = clean_narration(text)
    sentences = [x.strip() for x in re.split(r"(?<=[.!?।])\s+", text) if x.strip()]
    if not _part and len(sentences) > 1:
        # Speak sentence by sentence with real pauses - one rushed block
        # was the 'very fast and not good' narration.
        parts = []
        for i, sent in enumerate(sentences):
            part = Path(out_wav).with_suffix(f".s{i}.wav")
            synthesize_narration(sent, part, log, _part=True)
            parts.append(part)
            pause = Path(out_wav).with_suffix(f".p{i}.wav")
            subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
                            "anullsrc=r=44100:cl=mono", "-t", "0.45",
                            "-c:a", "pcm_s16le", str(pause)], check=True)
            parts.append(pause)
        listing = Path(out_wav).with_suffix(".concat.txt")
        listing.write_text("\n".join(f"file '{x}'" for x in parts), encoding="utf-8")
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c:a", "pcm_s16le", str(out_wav)], check=True)
        return out_wav
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from telugu_book.audio import synthesize_text, tts_status
        status = tts_status()
        if status["available"]:
            log(f"Telugu narration voice: {status['detail']}")
            synthesize_text(text, out_wav, force=True, rate=SAY_RATE)
            return out_wav
        detail = status["detail"]
    except Exception as exc:
        detail = str(exc)
    if sys.platform.startswith("win"):
        ps = ("Add-Type -AssemblyName System.Speech; "
              "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "$v=$s.GetInstalledVoices() | Where-Object {$_.VoiceInfo.Culture.Name -like 'te*'} | Select-Object -First 1; "
              "if(-not $v){exit 3}; $s.SelectVoice($v.VoiceInfo.Name); $s.Rate=-2; "
              f"$s.SetOutputToWaveFile('{out_wav}'); $s.Speak([Console]::In.ReadToEnd()); $s.Dispose()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           input=text, text=True, capture_output=True)
        if r.returncode == 0 and Path(out_wav).exists():
            log("Telugu narration voice: Windows SAPI Telugu voice")
            return out_wav
        detail += "; no Windows Telugu SAPI voice"
    raise RuntimeError(
        "Telugu narration voice not found, so no video was made (a silent "
        "video is useless). Mac: System Settings > Accessibility > Spoken "
        "Content > System Voice > Manage Voices > download Telugu voice "
        "(Lekha), then run again. Windows: Settings > Time & language > "
        "Speech > add Telugu voice. Detail: " + detail)

def narration_preflight(log):
    """Fail BEFORE generating clips if narration cannot be spoken."""
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from telugu_book.audio import tts_status
        status = tts_status()
        if status["available"]:
            log(f"Narration ready: {status['detail']}")
            return True
        detail = status["detail"]
    except Exception as exc:
        detail = str(exc)
    if sys.platform.startswith("win"):
        return True  # SAPI checked at synthesis time
    raise RuntimeError(
        "Telugu narration voice not found, so no video was made (a silent "
        "video is useless). Mac: System Settings > Accessibility > Spoken "
        "Content > System Voice > Manage Voices > download Telugu voice "
        "(Lekha), then press Make again. Detail: " + detail)

def music_filter(duration):
    """Audible tanpura-style background music: Sa-Pa-Sa harmonics with slow
    tremolo and echo, mixed UNDER the narration (not the old near-silent
    sine drone at -47 dB that nobody could hear)."""
    return (f"[2:a]asplit=4[a][b][c][d];"
            f"[b]asetrate=44100*1.5,aresample=44100,volume=0.55[b2];"
            f"[c]asetrate=44100*2,aresample=44100,volume=0.4[c2];"
            f"[d]asetrate=44100*3,aresample=44100,volume=0.18[d2];"
            f"[a][b2][c2][d2]amix=inputs=4:normalize=0,"
            f"tremolo=f=0.4:d=0.35,lowpass=f=900,"
            f"aecho=0.8:0.7:420:0.25,volume=0.07,atrim=0:{duration:.3f}[music]")

def quality_check(out_mp4, joined, duration, cues, log):
    """Verify the delivered file actually has narration-level audio,
    burned subtitles and the right length. Fail loudly, never deliver
    another useless video silently."""
    problems = []
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type", "-of", "csv=p=0", str(out_mp4)],
                       capture_output=True, text=True)
    kinds = r.stdout.split()
    if "video" not in kinds or "audio" not in kinds:
        problems.append(f"missing stream (found {kinds})")
    actual = probe_duration(out_mp4)
    if abs(actual - duration) > 1.5:
        problems.append(f"duration {actual:.1f}s != target {duration:.0f}s")
    r = subprocess.run([ffmpeg(), "-i", str(out_mp4), "-af", "volumedetect",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", r.stderr or "")
    mean_db = float(m.group(1)) if m else -99.0
    if mean_db < -35:
        problems.append(f"audio too quiet (mean {mean_db:.1f} dB) - narration/music missing")
    sub_diff = None
    if cues:
        mid = (cues[len(cues) // 2][0] + cues[len(cues) // 2][1]) / 2
        frames = []
        for src in (joined, out_mp4):
            tmp = Path(tempfile.mktemp(suffix=".png"))
            subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{mid:.2f}",
                            "-i", str(src), "-frames:v", "1", str(tmp)],
                           capture_output=True)
            frames.append(tmp)
        try:
            from PIL import Image
            import statistics
            bands = []
            for f in frames:
                im = Image.open(f).convert("L")
                bands.append(list(im.crop((0, int(im.height * 0.78),
                                            im.width, im.height)).getdata()))
            sub_diff = statistics.mean(abs(a - b) for a, b in zip(*bands))
            if sub_diff < 2.0:
                problems.append(f"subtitles not visible in final frame (diff {sub_diff:.2f})")
        except Exception as exc:
            problems.append(f"subtitle verification failed: {exc}")
        finally:
            for f in frames:
                f.unlink(missing_ok=True)
    log(f"Quality check: duration {actual:.1f}s, audio mean {mean_db:.1f} dB, "
        f"subtitle frame diff {sub_diff if sub_diff is None else round(sub_diff, 2)}, "
        f"streams {kinds}")
    if problems:
        raise RuntimeError("Video quality check FAILED: " + "; ".join(problems) +
                           ". The file was not delivered as finished.")
    log("Quality check PASSED: narration/music audible, subtitles burned, length correct")
    return {"duration": actual, "mean_db": mean_db, "subtitle_diff": sub_diff}


def make_video(script_path, out_mp4, duration=120.0, aspect=DEFAULT_ASPECT, model=DEFAULT_MODEL,
               subtitles=True, log=lambda m: None, progress_emit=None,
               heartbeat_seconds=5.0, preset=DEFAULT_PRESET,
               checkpoint_root=None, music=True, verify=True, plan=None, use_llm_plan=True,
               preview_only=False) -> dict:
  if preset not in PRESETS:
    raise ValueError(f"Unknown preset {preset!r}; choose fast, balanced or quality")
  _emit_state = {}
  def _emit(snap):
      _emit_state["snap"] = snap
      if snap.get("log_file"):
          try:
              _pj = Path(snap["log_file"]).parent / "progress.json"
              _tmp = _pj.with_suffix(".part.json")
              _tmp.write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
              _tmp.replace(_pj)
          except OSError:
              pass
      if progress_emit:
          progress_emit(snap)
  with Progress(log, emit=_emit, heartbeat_seconds=heartbeat_seconds) as progress:
    progress.update(percent=1, stage="Reading Telugu script", force_log=True)
    title, script_scenes = parse_script(script_path)
    narration_preflight(log)  # fail before clip generation, never silent
    requested_duration = float(duration)
    full_text = " ".join(sc.narration for sc in script_scenes)
    natural = natural_narration_seconds(full_text)
    if natural > duration * 1.05:
        # The benchmark is ~2 min for this script; squeezing it into 60s
        # made narration very fast and bad. Extend, never speed up.
        duration = float(int(natural + 0.5))
        log(f"Narration pace: script needs ~{natural:.0f}s at a calm "
            f"{NARRATION_WPM} wpm, so length extended {requested_duration:.0f}s -> "
            f"{duration:.0f}s instead of speeding the voice up.")
    else:
        log(f"Narration pace: ~{natural:.0f}s of calm narration in a "
            f"{duration:.0f}s video ({len(full_text.split())} words).")
    scenes, durations = split_shots(script_scenes, duration, preset)
    est_shots, est_min = estimate_minutes(duration, preset, model)
    log(f"Shot plan: {len(script_scenes)} script scene(s) split into {len(scenes)} "
        f"shots of ~{PRESETS[preset]['shot_seconds']:.0f}s each (new clip, prompt, "
        f"seed and framing per shot - nothing loops). Estimated generation "
        f"~{est_min:.0f} min ({est_min/60:.1f} h) on M2 Max at {preset} preset "
        f"(calibrated from the measured 7+ hour .65 run; preview one shot first).")
    w, h = ASPECTS.get(aspect, ASPECTS[DEFAULT_ASPECT])
    gw, gh = preset_dims(aspect, preset)
    cfg = PRESETS[preset]
    ckpt = Path(checkpoint_root) if checkpoint_root else checkpoint_dir(
        script_path, duration, aspect, preset, model, subtitles)
    ckpt.mkdir(parents=True, exist_ok=True)
    plan_file = ckpt / "plan.json"
    if plan is None and plan_file.exists():
        try:
            plan = json.loads(plan_file.read_text(encoding="utf-8"))["shots"]
            log(f"Scene plan reused from {plan_file} ({len(plan)} shots)")
        except Exception:
            plan = None
    if plan is None or len(plan) != len(scenes):
        plan, plan_source = plan_shots(scenes, durations, log, use_llm=use_llm_plan)
        plan_file.write_text(json.dumps({"source": plan_source, "shots": plan},
                                        ensure_ascii=False, indent=1), encoding="utf-8")
    for i, x in enumerate(plan):
        log(f"Shot {i+1}/{len(scenes)} context: {x.get('action') or x['prompt_en'][:110]}")
    log_file = ckpt / "video.log"
    _orig_log = log
    def log(message, _orig=_orig_log, _file=log_file):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        try:
            with open(_file, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass
        _orig(message)
    progress.log = log  # heartbeat/progress lines also go to the detailed log file
    (ckpt / "job.json").write_text(json.dumps(
        {"title": title, "scenes": len(scenes), "duration": duration,
         "aspect": aspect, "preset": preset, "model": model,
         "subtitles": bool(subtitles), "music": bool(music), "script": str(script_path),
         "output": str(out_mp4), "build": BUILD, "preview_only": bool(preview_only),
         "checkpoint_format": CHECKPOINT_FORMAT}, ensure_ascii=False, indent=1), encoding="utf-8")
    reused = sum(1 for i in range(len(scenes))
                 if (ckpt / f"seg-{i:03d}.mp4").exists()
                 and (ckpt / f"seg-{i:03d}.mp4").stat().st_size > 10000)
    log(f"{BUILD} | {title} | {len(scenes)} scenes | target {duration:.0f}s | "
        f"preset {preset} ({cfg['steps']} steps, generate {gw}x{gh}, "
        f"{cfg['frames']} frames/scene, upscale to {w}x{h}) | "
        f"checkpoints {reused}/{len(scenes)} scenes already done (resume reuses them) | "
        f"visual: REAL AI VIDEO ({model}) - no cartoon/backdrop fallback")
    scene_states = [{"scene": i + 1, "title": (sc.title or f"Scene {i+1}"),
                     "seconds": round(durations[i], 1),
                     "status": "done (checkpoint)" if (ckpt / f"seg-{i:03d}.mp4").exists()
                     and (ckpt / f"seg-{i:03d}.mp4").stat().st_size > 10000 else "waiting",
                     "prompt": build_shot_prompt(sc, i + 1, plan[i])} for i, sc in enumerate(scenes)]
    previews = [f"preview-{i:03d}.jpg" for i in range(len(scenes))
                if (ckpt / f"preview-{i:03d}.jpg").exists()]
    log(f"Detailed log file: {log_file}")
    log(f"Checkpoint/resume folder: {ckpt} (finished scenes are reused; stop is safe)")
    for st in scene_states:
        log(f"Scene {st['scene']}/{len(scenes)} plan: {st['seconds']}s, {st['status']}, prompt: {st['prompt']}")
    progress.update(percent=2, stage="Script read", scene=0, scenes=len(scenes),
                    detail=f"{len(scenes)} scenes, target {duration:.0f}s",
                    preset=preset, reused=reused, scenes_done=reused,
                    log_file=str(log_file), scene_states=scene_states,
                    previews=previews, force_log=True)
    gen = VideoModel(model)
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="telugu-real-video-", ignore_cleanup_errors=True) as td:
        work = ckpt  # persistent: finished scenes survive stop/restart
        segs = []
        scene_started = []
        for i, (scene, dur) in enumerate(zip(scenes, durations)):
            scene_started.append(time.monotonic())
            raw = work / f"clip-{i:03d}.mp4"
            seg = work / f"seg-{i:03d}.mp4"
            span = 68.0 / len(scenes)
            if seg.exists() and seg.stat().st_size > 10000:
                segs.append(seg)
                scene_states[i]["status"] = "done (reused checkpoint)"
                if extract_preview(seg, work / f"preview-{i:03d}.jpg", log):
                    previews = sorted(set(previews + [f"preview-{i:03d}.jpg"]))
                progress.update(percent=22 + (i + 1) * span, stage="Scene ready",
                                scene=i + 1, scenes=len(scenes),
                                detail="reused checkpoint, not regenerated",
                                scenes_done=i + 1, scene_states=scene_states,
                                previews=previews,
                                message=f"Scene {i+1}/{len(scenes)} reused from checkpoint (stop/resume)",
                                force_log=True)
                if preview_only:
                    break
                continue
            if not (raw.exists() and raw.stat().st_size > 10000):
                part = work / f"clip-{i:03d}.part.mp4"
                scene_states[i]["status"] = "generating"
                progress.update(scene_states=scene_states, scenes_done=i)
                gen.clip(build_shot_prompt(scene, i + 1, plan[i]), dur, gw, gh, part, seed=1000 + i * 17, log=log,  # varied seed; consistency from character/world description
                         progress=progress, scene_index=i + 1, scene_total=len(scenes),
                         percent_from=22 + i * span, percent_to=22 + (i + 1) * span,
                         preset=preset)
                part.replace(raw)  # atomic: a stopped scene is never half-reused
            else:
                log(f"Scene {i+1}/{len(scenes)} raw clip reused from checkpoint; rendering only")
            scene_states[i]["status"] = "rendering"
            progress.update(percent=22 + i * span + span * 0.92,
                            stage="Rendering scene", scene=i + 1, scene_states=scene_states,
                            scenes=len(scenes), detail="trimming clip to scene length",
                            force_log=True)
            seg_part = work / f"seg-{i:03d}.part.mp4"
            clip_seconds = cfg["frames"] / float(resolve_model(model)[1].get("fps", 16))
            run([ffmpeg(), "-y", "-i", raw, "-filter_complex",
                 render_filter(dur, clip_seconds, w, h, i + 1),
                 "-map", "[v]", "-t", f"{dur:.3f}", "-an", "-c:v", "libx264",
                 "-preset", cfg.get("x264", "faster"), "-crf", str(cfg.get("crf", 18)), seg_part], log)
            seg_part.replace(seg)
            segs.append(seg)
            scene_states[i]["status"] = "done"
            if extract_preview(seg, work / f"preview-{i:03d}.jpg", log):
                previews = sorted(set(previews + [f"preview-{i:03d}.jpg"]))
                log(f"Scene {i+1} preview frame: {work / f'preview-{i:03d}.jpg'}")
            avg_scene = (time.monotonic() - scene_started[0]) / (i + 1)
            eta = avg_scene * (len(scenes) - i - 1) + 20
            progress.update(percent=22 + (i + 1) * span, stage="Scene ready",
                            scene=i + 1, scenes=len(scenes),
                            detail=f"{dur:.1f}s clip", eta_seconds=eta,
                            scenes_done=i + 1, scene_states=scene_states, previews=previews,
                            message=f"Scene {i+1}/{len(scenes)} real-motion clip ready ({dur:.1f}s)",
                            force_log=True)
            if preview_only:
                break
        if preview_only:
            preview_mp4 = work / "preview-shot.mp4"
            shutil.copyfile(segs[0], preview_mp4)
            result = {"title": title, "preview_only": True, "scenes": len(scenes),
                      "output": str(preview_mp4), "checkpoints": str(ckpt),
                      "plan": plan, "model": model, "preset": preset}
            progress.update(percent=100, stage="Preview shot ready - approve to make full video",
                            scene=1, scenes=len(scenes), eta_seconds=0, force_log=True)
            log("Preview shot ready: " + str(preview_mp4) +
                " - approve it in the Web UI before the full video is generated.")
            return result
        progress.update(percent=91, stage="Joining scenes", detail="rendering final MP4",
                        eta_seconds=20, force_log=True)
        concat = work / "concat.txt"
        concat.write_text("\n".join(f"file '{p}'" for p in segs), encoding="utf-8")
        joined = work / "joined.mp4"
        run([ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", concat,
             "-c", "copy", joined], log)
        progress.update(percent=94, stage="Adding Telugu narration, music and subtitles",
                        eta_seconds=15, force_log=True)
        cues = subtitle_cues(scenes, durations) if subtitles else []
        if subtitles:
            srt_path = work / "subs.srt"
            srt_path.write_text("\n".join(
                f"{i+1}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n"
                for i, (a, b, text) in enumerate(cues)), encoding="utf-8")
        # --- Telugu narration per shot, fitted to shot length ---
        narr_parts = []
        for i, (scene, dur) in enumerate(zip(scenes, durations)):
            part = work / f"narr-{i:03d}.wav"
            fitted = work / f"narrfit-{i:03d}.wav"
            if scene.narration.strip():
                if not (part.exists() and part.stat().st_size > 1000):
                    synthesize_narration(scene.narration, part, log)
                spoken = probe_duration(part)
                tempo = min(1.0, max(0.9, spoken / dur)) if spoken else 1.0  # never speed narration up
                run([ffmpeg(), "-y", "-i", part, "-af",
                     f"atempo={tempo:.3f},apad,atrim=0:{dur:.3f},aresample=44100",
                     "-c:a", "pcm_s16le", fitted], log)
            else:
                run([ffmpeg(), "-y", "-f", "lavfi", "-i",
                     "anullsrc=r=44100:cl=mono", "-t", f"{dur:.3f}",
                     "-c:a", "pcm_s16le", fitted], log)
            narr_parts.append(fitted)
        narr_list = work / "narr-concat.txt"
        narr_list.write_text("\n".join(f"file '{x}'" for x in narr_parts), encoding="utf-8")
        narration = work / "narration.wav"
        run([ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", narr_list,
             "-c:a", "pcm_s16le", narration], log)
        log(f"Telugu narration ready ({len(narr_parts)} shots); background music "
            f"{'ON, mixed under narration' if music else 'OFF'}; "
            f"{len(cues)} subtitle cues")
        # --- final mux: video + narration + music + burned subtitles ---
        inputs = [ffmpeg(), "-y", "-i", joined, "-i", narration]
        filters = []
        if music:
            inputs += ["-f", "lavfi", "-i", "sine=frequency=130.81:sample_rate=44100"]
            filters.append(music_filter(duration))
            filters.append("[1:a]volume=1.0,aresample=44100[voice]")
            filters.append("[voice][music]amix=inputs=2:duration=first:normalize=0,"
                           "loudnorm=I=-16:TP=-1.5:LRA=11[aout]")
        else:
            filters.append("[1:a]loudnorm=I=-16:TP=-1.5:LRA=11[aout]")
        video_label = "0:v"
        if cues:
            for i, (a, b, text) in enumerate(cues):
                png = work / f"sub-{i:03d}.png"
                render_subtitle_png(text, w, h, png)
                inputs += ["-i", str(png)]
            label = "0:v"
            for i, (a, b, text) in enumerate(cues):
                nxt = f"v{i}"
                filters.append(f"[{label}][{i + (3 if music else 2)}:v]overlay=0:0:"
                               f"enable='between(t,{a:.3f},{b:.3f})'[{nxt}]")
                label = nxt
            video_label = label
        run(inputs + ["-filter_complex", ";".join(filters),
                      "-map", f"[{video_label}]" if cues else "0:v",
                      "-map", "[aout]", "-t", f"{duration:.3f}",
                      "-c:v", "libx264", "-preset", cfg.get("x264", "faster"),
                      "-crf", str(cfg.get("crf", 18)), "-c:a", "aac",
                      "-b:a", "160k", "-movflags", "+faststart", out_mp4], log)
        qc = quality_check(out_mp4, joined, duration, cues, log) if verify else {}
    result = {"title": title, "scenes": len(scenes), "target_seconds": duration, "requested_seconds": requested_duration,
              "visual": "real AI video", "model": model, "preset": preset,
              "checkpoints": str(ckpt), "output": str(out_mp4),
              "shots": len(scenes), "narration": True, "music": bool(music),
              "subtitle_cues": len(cues), "quality_check": qc,
              "log_file": str(log_file), "previews": previews,
              "scene_states": scene_states, "plan": plan}
    progress.update(percent=100, stage="Done", scene=len(scenes), scenes=len(scenes),
                    detail="MP4 ready to download", eta_seconds=0,
                    scenes_done=len(scenes), scene_states=scene_states,
                    previews=previews, force_log=True)
    log("Done: " + json.dumps(result, ensure_ascii=False))
    return result


def resume_plan(meta, scenes_done):
    """How a Previous-videos checkpoint may continue, honestly.

    Returns (mode, button_label, status_text):
    - "reuse": current-format full job interrupted - Resume reuses the
      exact checkpoint folder (passed explicitly, never recomputed).
    - "approve": current-format preview shot done, not yet approved -
      the button IS the explicit approval; preview shot is reused.
    - "preview": older-format checkpoint (old scenes NOT reused, shot
      plan changed in .66) or nothing done yet - preview one shot first,
      full video only after approval. Never a silent full generation.
    """
    meta = meta or {}
    scenes = int(meta.get("scenes") or 0)
    preset = meta.get("preset") if meta.get("preset") in PRESETS else DEFAULT_PRESET
    duration = float(meta.get("duration") or 120)
    _, est_min = estimate_minutes(duration, preset, meta.get("model"))
    if is_current_checkpoint(meta) and meta.get("preview_only") and scenes_done:
        return ("approve",
                "\u25b6 Approve preview & make full video (reuses preview shot)",
                "Preview shot ready - watch it, then approve to make the full "
                "video (preview shot is reused, not regenerated)")
    if is_current_checkpoint(meta) and scenes_done:
        return ("reuse",
                "\u25b6 Resume / finish this video (reuses done scenes)",
                f"Not finished - {scenes_done}/{scenes} scenes checkpointed; "
                "Resume finishes it without regenerating done scenes")
    if is_current_checkpoint(meta):
        return ("preview",
                "\u25b6 Preview one shot first (no scene done yet)",
                "Not finished - no scene completed yet; preview one shot "
                "first, then approve the full video")
    old_build = meta.get("build") or "older build"
    return ("preview",
            f"\u25b6 Start fresh \u2014 preview one shot first (old scenes not "
            f"reused \u2014 shot plan changed; full ~{est_min:.0f} min at "
            f"{preset} after you approve)",
            f"Older build ({old_build}) - {scenes_done}/{scenes} old scenes "
            "will NOT be reused (shot plan changed in .66). Start fresh: "
            "preview one shot first, full video only after you approve it "
            f"(~{est_min:.0f} min at {preset} for {duration:.0f}s).")


def previous_videos(data_root=None):
    """List earlier video jobs from checkpoints + finished MP4s, so a
    previous creation is visible/resumable without re-uploading."""
    data = Path(data_root) if data_root else DATA
    out = []
    ck_root = data / "video-checkpoints"
    if ck_root.exists():
        for ck in sorted(ck_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not ck.is_dir():
                continue
            meta = {}
            try:
                meta = json.loads((ck / "job.json").read_text(encoding="utf-8"))
            except Exception:
                pass
            scenes = int(meta.get("scenes") or 0)
            done = sum(1 for f in ck.glob("seg-*.mp4") if f.stat().st_size > 10000)
            if not scenes:
                scenes = max(done, len(list(ck.glob("clip-*.mp4"))))
                meta = {**meta, "scenes": scenes}
            # finished final MP4 for this checkpoint, if recorded
            final = meta.get("output") or ""
            download = ""
            if final and Path(final).exists() and not meta.get("preview_only"):
                download = "api/video/" + Path(final).stem
            script = find_script_for_checkpoint(ck, meta, data)
            preview = "api/checkpoint-preview/" + ck.name if (ck / "preview-000.jpg").exists() else ""
            mode, label, status = resume_plan(meta, done)
            if download:
                mode, label, status = "", "", "Finished"
            out.append({"checkpoint": ck.name, "title": meta.get("title") or ck.name,
                        "scenes": scenes, "scenes_done": done,
                        "duration": meta.get("duration") or 60,
                        "preset": meta.get("preset") or DEFAULT_PRESET,
                        "aspect": meta.get("aspect") or DEFAULT_ASPECT,
                        "build": meta.get("build") or "",
                        "current_format": is_current_checkpoint(meta),
                        "resume_mode": mode, "resume_label": label,
                        "status": status, "download": download,
                        "preview": preview, "can_resume": bool(script) and not download,
                        "script": str(script) if script else ""})
    return out


def _unique_script_match(candidates):
    """Return the candidate only if all matches have identical bytes;
    ambiguous different scripts with the same name/title -> None (honest:
    ask for the .docx again instead of generating from the wrong script)."""
    if not candidates:
        return None
    digests = set()
    for cand in candidates:
        try:
            digests.add(hashlib.sha256(cand.read_bytes()).hexdigest())
        except OSError:
            return None
    return candidates[0] if len(digests) == 1 else None


def find_script_for_checkpoint(ck, meta, data_root=None):
    """Find the uploaded script for a checkpoint.

    Order: recorded script path; current-format checkpoint key match;
    then fallbacks that also work for OLD checkpoints (whose key was
    computed with a pre-.66 format and can never match checkpoint_dir):
    uploaded filename (<jobid>-<original name>) and script title.
    """
    data = Path(data_root) if data_root else DATA
    meta = meta or {}
    if meta.get("script") and Path(meta["script"]).exists():
        return Path(meta["script"])
    candidates = [c for c in sorted(data.glob("*.*"))
                  if c.is_file() and c.suffix.lower() in (".docx", ".txt", ".md")]
    for cand in candidates:
        try:
            key = checkpoint_dir(cand, float(meta.get("duration") or 60),
                                 meta.get("aspect") or DEFAULT_ASPECT,
                                 meta.get("preset") or DEFAULT_PRESET,
                                 meta.get("model") or DEFAULT_MODEL,
                                 bool(meta.get("subtitles", True)))
        except Exception:
            continue
        # checkpoint_dir is rooted at ROOT/web-data; compare folder name
        if key.name == Path(ck).name:
            return cand
    # Old-checkpoint fallback 1: original filename (uploads are stored as
    # <jobid>-<original name>, and meta.script keeps the original path).
    original = Path(str(meta.get("script") or "")).name
    if original:
        match = _unique_script_match(
            [c for c in candidates
             if c.name == original or c.name.endswith("-" + original)])
        if match:
            return match
    # Old-checkpoint fallback 2: script title inside the .docx.
    title = str(meta.get("title") or "").strip()
    if title:
        titled = []
        for cand in candidates:
            try:
                cand_title, _ = parse_script(cand)
            except Exception:
                continue
            if cand_title.strip() == title:
                titled.append(cand)
        match = _unique_script_match(titled)
        if match:
            return match
    return None


def resume_checkpoint(ck_name, data_root=None):
    """Previous-videos continue action. Returns (http_code, payload).

    Current-format checkpoints resume in their exact folder (reuse is
    guaranteed, not recomputed). Older checkpoints NEVER start a full
    generation and never claim reuse: they start a fresh preview-one-shot
    job (new .66-format checkpoints); the full video needs approval.
    """
    data = Path(data_root) if data_root else DATA
    ck_name = Path(str(ck_name or "")).name
    ck = data / "video-checkpoints" / ck_name
    if not ck_name or not ck.is_dir():
        return 404, {"error": "Previous video checkpoint not found. "
                              "Choose the script again and press "
                              "'1. Plan scenes + preview one shot'."}
    try:
        meta = json.loads((ck / "job.json").read_text(encoding="utf-8"))
    except Exception:
        meta = {}
    current = is_current_checkpoint(meta)
    script = find_script_for_checkpoint(ck, meta, data)
    if not script:
        if current:
            return 404, {"error": "Original script for this previous video "
                                  "was not found in web-data. Choose the same "
                                  ".docx again and press '1. Plan scenes + "
                                  "preview one shot' - with the same settings "
                                  "the done scenes in this checkpoint are reused."}
        return 404, {"error": "Original script for this older previous video "
                              "was not found in web-data. Choose the same "
                              ".docx again and press '1. Plan scenes + preview "
                              "one shot' - old scenes are NOT reused (shot "
                              "plan changed in .66), and the full video is "
                              "made only after you approve the preview."}
    done = sum(1 for f in ck.glob("seg-*.mp4") if f.stat().st_size > 10000)
    mode, label, status = resume_plan(meta, done)
    preset = meta.get("preset") if meta.get("preset") in PRESETS else DEFAULT_PRESET
    common = dict(music=bool(meta.get("music", True)),
                  model=meta.get("model") or DEFAULT_MODEL_KEY)
    if mode in ("reuse", "approve"):
        job_id = start_job(
            script, meta.get("duration") or 60,
            meta.get("aspect") or DEFAULT_ASPECT, preset,
            bool(meta.get("subtitles", True)), checkpoint_root=ck,
            preview_only=False,
            label=(f"Approved preview for {meta.get('title') or ck_name}; "
                   f"making full video, preview shot reused (checkpoint {ck_name})"
                   if mode == "approve" else
                   f"Resuming previous video {meta.get('title') or ck_name} "
                   f"(checkpoint {ck_name}); done scenes are reused"),
            **common)
        return 200, {"job": job_id, "preview": False, "resume_mode": mode,
                     "message": label}
    # preview mode: fresh one-shot gate. Current-but-empty checkpoints keep
    # their folder; older checkpoints get a new current-format folder and
    # their old scenes are not touched or reused.
    job_id = start_job(
        script, meta.get("duration") or 120,
        meta.get("aspect") or DEFAULT_ASPECT, preset,
        bool(meta.get("subtitles", True)),
        checkpoint_root=ck if current else None,
        preview_only=True,
        label=(f"Preview one shot for {meta.get('title') or ck_name} "
               "(no scene done yet; full video only after approval)"
               if current else
               f"Starting fresh from older checkpoint {ck_name} "
               f"({meta.get('build') or 'older build'}): old scenes are NOT "
               "reused (shot plan changed in .66). Preview one shot first - "
               "full video only after you approve it."),
        **common)
    return 200, {"job": job_id, "preview": True, "resume_mode": mode,
                 "message": label}


# ---- Web UI (stdlib, localhost only) ----
DATA = ROOT / "web-data"
JOBS: dict[str, dict] = {}
PAGE = """<!doctype html><html lang="te"><head><meta charset="utf-8">
<title>Telugu Real-Motion Video</title>
<style>body{font-family:system-ui,sans-serif;background:#141432;color:#f5f0e0;margin:0}
main{max-width:720px;margin:auto;padding:24px}h1{color:#ffcd5c}
.card{background:#1e1e46;border-radius:14px;padding:20px}label{display:block;margin:12px 0 4px;font-weight:600}
select,input{width:100%;padding:10px;border-radius:8px}button{background:#f5a642;border:0;padding:14px;width:100%;
border-radius:10px;font-size:17px;font-weight:700;cursor:pointer}pre{background:#0c0c22;padding:12px;white-space:pre-wrap}
video{width:100%}.bar{height:18px;background:#0c0c22;border-radius:9px;overflow:hidden}
.bar>i{display:block;height:100%;width:0;background:#f5a642;transition:width .5s}
#status{font-size:18px;font-weight:700;margin:12px 0 6px}#meta{color:#cfc7a8;margin:0 0 10px}.dash{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:12px 0}.dash div{background:#141432;border-radius:10px;padding:10px}.dash b{display:block;font-size:18px;color:#ffcd5c}.dash span{color:#cfc7a8;font-size:12px;text-transform:uppercase;letter-spacing:.05em}.scenes{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:10px 0}.scene{background:#141432;border-radius:10px;padding:8px}.scene img{width:100%;border-radius:8px}pre{max-height:340px;overflow:auto;font-size:12px}</style></head><body><main>
<h1>🎬 తెలుగు వీడియో</h1>
<p>Telugu Word (.docx) script → <b>real-motion AI video (photorealistic, not cartoon)</b>.
First run downloads the local AI video model (large, one time).</p>
<div class="card">
<label>1. Script file (.docx)</label><input type="file" id="file" accept=".docx,.txt,.md">
<label>2. Video length (seconds)</label><input type="number" id="duration" value="120" min="10" max="1800">
<label>Aspect</label><select id="aspect"><option selected>9:16</option><option>16:9</option>
<option>1:1</option><option>4:5</option></select>
<label>Video model (local, realistic motion only)</label><select id="model">
<option value="wan2.2-5b" selected>Wan 2.2 TI2V-5B — RECOMMENDED: 720p/24fps realistic, M2 Max 64GB</option>
<option value="wan-14b">Wan 2.1 14B — best local quality, very slow (preview first; full = overnight)</option>
<option value="wan-1.3b">Wan 2.1 1.3B — draft only, too weak for realistic final</option>
<option value="ltx">LTX-Video — fastest, motion less realistic</option>
<option value="cogvideox-5b">CogVideoX-5B — good quality, slow</option></select>
<label>Speed / quality</label><select id="preset">
<option value="fast">Fast — 14 steps, 288x512, 12s shots (~15-25 min for 2 min)</option>
<option value="balanced" selected>Balanced (default) — 20 steps, 288x512, 10s shots (~35-60 min for 2 min)</option>
<option value="quality">Quality — 32 steps, 432x768, 8s shots (~4-5 hours for 2 min)</option></select><p id="estimate"></p>
<p>Finished scenes are checkpointed: if you stop and run the same script with the
same settings again, completed scenes are reused, not regenerated. Videos from
before .66 use an older shot plan, so their scenes are <b>not</b> reused &mdash;
Previous videos below labels them &lsquo;Start fresh &mdash; preview one shot
first&rsquo; and never starts a full video without your preview approval.</p>
<label><input type="checkbox" id="subtitles" checked style="width:auto"> Telugu subtitles (burned in, verified)</label>
<label><input type="checkbox" id="music" checked style="width:auto"> Background music (audible, under narration)</label>
<p><b>Telugu narration is always included</b> (local Telugu voice). The script is split
into short shots (new real-motion clip, prompt and framing every 8–12 seconds) — nothing loops.
A quality check verifies narration/music volume, burned subtitles and length before delivery. Narration is calm: if the script needs longer than the chosen length, the video is extended instead of speeding the voice up. Default is vertical 9:16 with one consistent seeker character.</p>
<p><b>Preview approval gate (new):</b> 1) Plan + preview one shot — the local LLM
(gemma4:31b via Ollama) plans context-matched shots and one real shot is generated.
2) Watch it. 3) Approve &amp; make full video (preview shot is reused).</p>
<p><button type="button" id="preview">1. Plan scenes + preview one shot</button></p>
<label><input type="checkbox" id="skipgate" style="width:auto"> Skip preview gate (not recommended)</label>
<p><button type="button" id="go" disabled>2. Approve preview &amp; make full video</button></p>
<div id="status">Ready — choose a script and press Make.</div>
<div class="bar"><i id="barfill"></i></div><p id="meta"></p>
<div class="dash" id="dash">
<div><span>Stage</span><b id="dStage">Ready</b></div>
<div><span>Scene</span><b id="dScene">–</b></div>
<div><span>Diffusion step</span><b id="dStep">–</b></div>
<div><span>Speed</span><b id="dSpeed">–</b></div>
<div><span>Elapsed</span><b id="dElapsed">0:00</b></div>
<div><span>ETA</span><b id="dEta">estimating…</b></div>
<div><span>Scenes done</span><b id="dDone">0</b></div>
<div><span>Reused (resume)</span><b id="dReused">0</b></div>
<div><span>Preset / device</span><b id="dPreset">–</b></div>
<div><span>Model</span><b id="dModel" style="font-size:13px">–</b></div>
</div>
<h3>Scenes &amp; preview frames</h3><div class="scenes" id="scenes"><p>Scene plan and a preview frame for each finished scene appear here. Finished scenes are checkpointed — stopping is safe, re-running the same script/settings resumes.</p></div>
<p id="loglink"></p>
<pre id="log">Ready.</pre><div id="result"></div>
<h3>Previous videos</h3><div id="previous"><p>Loading previous videos\u2026</p></div></div>
<small>BUILD</small></main><script>
window.onerror=(m)=>{const st=document.getElementById('status'),lg=document.getElementById('log');
 if(st)st.textContent='Page error: '+m+' \u2014 reload this page; if it repeats, send this message.';
 if(lg)lg.textContent='ERROR: '+m;};
function pollJob(jobId,preview){try{localStorage.setItem('teluguVideoJob',jobId)}catch(e){}
 const log=document.getElementById('log'),status=document.getElementById('status'),
 meta=document.getElementById('meta'),bar=document.getElementById('barfill'),go=document.getElementById('go');
  let failures=0;
  const tick=async()=>{
   try{
    const r=await fetch('api/job/'+jobId+'?t='+Date.now(),{cache:'no-store'});
    if(!r.ok)throw new Error('HTTP '+r.status);
    const s=await r.json();failures=0;
    const p=s.progress||{};
    status.textContent=(p.percent??0)+'% \u00b7 '+(p.stage||s.status)+
     (p.scenes?' \u00b7 scene '+p.scene+'/'+p.scenes:'');
    bar.style.width=(p.percent||0)+'%';
    meta.textContent=(p.detail?p.detail+' \u00b7 ':'')+'elapsed '+(p.elapsed||'0:00')+
     ' \u00b7 ETA '+(p.eta||'estimating\u2026')+' \u00b7 updates every second \u2014 keep this tab open';
    const set=(id,v)=>document.getElementById(id).textContent=v;
    set('dStage',p.stage||s.status);set('dScene',p.scenes?p.scene+' / '+p.scenes:'\u2013');
    set('dStep',p.steps?p.step+' / '+p.steps:'\u2013');set('dSpeed',p.speed||'\u2013');
    set('dElapsed',p.elapsed||'0:00');set('dEta',p.eta||'estimating\u2026');
    set('dDone',(p.scenes_done||0)+' done \u00b7 '+(p.scenes_remaining??'\u2013')+' left');
    set('dReused',p.reused||0);set('dPreset',(p.preset||'\u2013')+(p.device?' \u00b7 '+p.device:''));
    set('dModel',p.model||'\u2013');
    if(p.scene_states&&p.scene_states.length){document.getElementById('scenes').innerHTML=
     p.scene_states.map((x,i)=>'<div class="scene">'+
     ((p.previews||[]).includes('preview-'+String(i).padStart(3,'0')+'.jpg')?
      '<img src="api/preview/'+jobId+'/preview-'+String(i).padStart(3,'0')+'.jpg?t='+Date.now()+'">':'')+
     '<b>Scene '+x.scene+'</b> \u00b7 '+x.seconds+'s<br>'+x.status+'</div>').join('');}
    if(p.log_file)document.getElementById('loglink').innerHTML=
     'Detailed log: '+p.log_file+' \u00b7 <a href="api/log/'+jobId+'" download="video.log">\u2b07 Download detailed log</a>';
    log.textContent=(s.log||[]).join('\\n');log.scrollTop=log.scrollHeight;
    if(s.status==='done'){clearInterval(poll);
     if(preview){previewApproved=true;go.disabled=false;
      document.getElementById('result').innerHTML='<h3>Preview shot \u2014 watch, then approve</h3><video controls autoplay loop src="api/video/'+jobId+'"></video>'+
      '<p>If this shot looks real and matches the narration, press <b>2. Approve preview &amp; make full video</b>. '+
      'If not, change model/preset/script and preview again \u2014 no full video was generated. '+
      'If you started this preview from Previous videos, approve it there: Previous videos \u2192 Approve preview &amp; make full video.</p>';loadPrevious();}
     else{go.disabled=false;
      document.getElementById('result').innerHTML='<video controls src="api/video/'+jobId+'"></video>'+
      '<p><a href="api/video/'+jobId+'" download="telugu-video.mp4">\u2b07 Download MP4</a></p>';loadPrevious();}}
    if(s.status==='error'){clearInterval(poll);go.disabled=false;loadPrevious();}
   }catch(e){failures++;
    meta.textContent='Video server restarting / recovering job ('+e.message+') \u2026 attempt '+failures+
     ' \u2014 progress is saved on disk and completed scenes are reused; do not press Make again.';
    if(failures>=60){clearInterval(poll);go.disabled=false;
     status.textContent='Video server did not recover. Quit launcher, relaunch, open Real Video \u2192 Previous videos and use its Resume / Start fresh button.';}}
  };
  tick();const poll=setInterval(tick,1000);
}
let previewApproved=false;
document.getElementById('skipgate').onchange=e=>{document.getElementById('go').disabled=!e.target.checked&&!previewApproved;};
function submitVideo(preview){
 const f=document.getElementById('file').files[0],log=document.getElementById('log');
 const status=document.getElementById('status'),meta=document.getElementById('meta'),
 bar=document.getElementById('barfill'),go=document.getElementById('go');
 if(!f){log.textContent='Choose a .docx script first (step 1 at the top), then press Make.';
  status.textContent='\u26a0 Choose a script first \u2014 step 1 at the top.';
  const fi=document.getElementById('file');fi.scrollIntoView({behavior:'smooth',block:'center'});
  fi.style.outline='3px solid #ff5c5c';fi.focus();return;}
 // Progress is visible IMMEDIATELY on click, before any network reply.
 go.disabled=true;bar.style.width='1%';
 status.textContent='1% \u00b7 Uploading script\u2026';
 meta.textContent='Uploading '+f.name+' ('+Math.max(1,Math.round(f.size/1024))+' KB) \u2014 progress updates every second.';
 log.textContent='Uploading script\u2026';
 const fd=new FormData();fd.append('file',f);
 fd.append('duration',document.getElementById('duration').value);
 fd.append('aspect',document.getElementById('aspect').value);
 fd.append('preset',document.getElementById('preset').value);
 fd.append('model',document.getElementById('model').value);
 fd.append('subtitles',document.getElementById('subtitles').checked?'1':'0');
 fd.append('music',document.getElementById('music').checked?'1':'0');
 fd.append('preview_approved',previewApproved?'1':'0');
 fd.append('skip_preview',document.getElementById('skipgate').checked?'1':'0');
 const xhr=new XMLHttpRequest();xhr.open('POST',preview?'api/preview':'api/make');xhr.timeout=120000;
 xhr.ontimeout=()=>{go.disabled=false;status.textContent='Upload timed out \u2014 reload and try again.';};
 xhr.upload.onprogress=e=>{if(e.lengthComputable){const pc=Math.max(1,Math.round(e.loaded/e.total*4));
  bar.style.width=pc+'%';status.textContent=pc+'% \u00b7 Uploading script\u2026';}};
 xhr.onerror=()=>{go.disabled=false;status.textContent='Upload failed \u2014 is the video maker running? Reload this page and try again.';};
 xhr.onload=()=>{
  let j={};try{j=JSON.parse(xhr.responseText)}catch(e){}
  if(xhr.status!==200||!j.job){go.disabled=false;
   status.textContent='Upload failed: '+(j.error||('HTTP '+xhr.status));return;}
  status.textContent='4% \u00b7 Script received \u2014 starting\u2026';bar.style.width='4%';
  pollJob(j.job,preview);
 };
 xhr.send(fd);
}
document.getElementById('preview').onclick=()=>submitVideo(true);
document.getElementById('go').onclick=()=>submitVideo(false);
async function loadPrevious(){
 const box=document.getElementById('previous');
 try{
  const r=await fetch('api/previous?t='+Date.now(),{cache:'no-store'});
  const j=await r.json();
  if(!j.previous||!j.previous.length){box.innerHTML='<p>No previous videos yet.</p>';return;}
  box.innerHTML=j.previous.map(v=>'<div class="scene" style="margin:8px 0">'+
   (v.preview?'<img src="'+v.preview+'?t='+Date.now()+'">':'')+
   '<b>'+v.title+'</b><br>'+v.scenes_done+'/'+v.scenes+' scenes done \u00b7 '+v.duration+'s \u00b7 '+v.preset+
   '<br>'+v.status+
   (v.download?'<br><a href="'+v.download+'" download="telugu-video.mp4">\u2b07 Download MP4</a>':'')+
   (v.can_resume?'<br><button type="button" data-resume="'+v.checkpoint+'" data-mode="'+(v.resume_mode||'')+'">'+(v.resume_label||'\u25b6 Continue')+'</button>':'')+
   '</div>').join('');
  box.querySelectorAll('[data-resume]').forEach(b=>b.onclick=()=>resumePrevious(b.dataset.resume,b.dataset.mode));
 }catch(e){box.innerHTML='<p>Could not load previous videos: '+e.message+'</p>';}
}
async function resumePrevious(ckpt,mode){
 const status=document.getElementById('status'),log=document.getElementById('log'),go=document.getElementById('go');
 status.textContent=mode==='preview'?'Starting fresh \u2014 preview one shot first (old scenes not reused)\u2026':
  mode==='approve'?'Approved \u2014 making full video (preview shot reused)\u2026':
  'Resuming previous video \u2014 done scenes are reused\u2026';
 log.textContent='Continuing checkpoint '+ckpt+' \u2026';go.disabled=true;
 try{
  const r=await fetch('api/resume',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({checkpoint:ckpt})});
  const j=await r.json();
  if(!r.ok||!j.job)throw new Error(j.error||('HTTP '+r.status));
  if(j.message)status.textContent=j.message;
  pollJob(j.job,!!j.preview);
 }catch(e){go.disabled=false;status.textContent='Continue failed: '+e.message;}
}
function updEst(){const d=+document.getElementById('duration').value||120;
 const base={fast:20,balanced:45,quality:270}[document.getElementById('preset').value]||45;
 const mf={'wan2.2-5b':1,'wan-14b':3,'wan-1.3b':0.35,'ltx':0.25,'cogvideox-5b':1.2}[document.getElementById('model').value]||1;
 const m=base*d/120*mf;
 document.getElementById('estimate').textContent='Honest estimate on M2 Max: ~'+Math.round(m)+' min ('+(m/60).toFixed(1)+' h) for '+d+'s at these settings (calibrated from the measured 7+ hour run). Preview one shot first.';}
['duration','preset','model'].forEach(id=>document.getElementById(id).addEventListener('change',updEst));updEst();
loadPrevious();try{const _j=localStorage.getItem('teluguVideoJob');if(_j)pollJob(_j);}catch(e){}
</script></body></html>"""


def _multipart(handler):
    import re as _re
    m = _re.search(r"boundary=(.+)$", handler.headers.get("Content-Type", ""))
    if not m:
        return {}, {}
    boundary = m.group(1).strip().strip('"').encode()
    body = handler.rfile.read(int(handler.headers.get("Content-Length", 0)))
    fields, files = {}, {}
    for part in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, data = part.split(b"\r\n\r\n", 1)
        data = data.rstrip(b"\r\n")
        if data.endswith(b"--"):
            data = data[:-2].rstrip(b"\r\n")
        nm = _re.search(rb'name="([^"]+)"', head)
        if not nm:
            continue
        fm = _re.search(rb'filename="([^"]*)"', head)
        if fm:
            files[nm.group(1).decode()] = (fm.group(1).decode("utf-8", "replace"), data)
        else:
            fields[nm.group(1).decode()] = data.decode("utf-8", "replace")
    return fields, files




# --- Crash-proof jobs (.65) -------------------------------------------------
# Generation runs in a SEPARATE worker process. In .64 it ran in a thread
# inside this server, so an OOM/native crash in Wan killed the server too:
# the main app proxy then returned HTTP 502 forever (attempt 1581) and the
# in-memory JOBS dict (all progress) was lost. Now the server is lightweight,
# every job/progress snapshot is persisted atomically under
# web-data/video-jobs/, and a dead worker/server is recovered from
# progress.json + scene checkpoints, auto-resuming once.
JOBS_DIR = DATA / "video-jobs"
_PROCS: dict[str, subprocess.Popen] = {}

def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)

def _job_path(job_id): return JOBS_DIR / f"{Path(str(job_id)).name}.json"

def save_job(job: dict) -> None:
    job["updated_at"] = time.time()
    _atomic_json(_job_path(job["id"]), job)
    JOBS[job["id"]] = job

def load_job(job_id):
    job_id = Path(str(job_id)).name
    if job_id in JOBS and JOBS[job_id].get("status") in ("done", "error"):
        return JOBS[job_id]
    f = _job_path(job_id)
    if f.exists():
        try:
            job = json.loads(f.read_text(encoding="utf-8"))
            JOBS[job_id] = job
            return job
        except Exception:
            pass
    return JOBS.get(job_id)

def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0); return True
    except Exception:
        return False

def _checkpoint_progress(job):
    """Recover last progress from checkpoint progress.json (disk truth)."""
    log_file = (job.get("progress") or {}).get("log_file", "")
    candidates = []
    if log_file:
        candidates.append(Path(log_file).parent / "progress.json")
    ck = (job.get("result") or {}).get("checkpoints") or job.get("checkpoint")
    if ck:
        candidates.append(Path(ck) / "progress.json")
    # newest checkpoint progress overall as last resort for this script
    for cand in candidates:
        try:
            if cand.exists():
                return json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            pass
    return None

def recover_jobs(auto_resume=True):
    """On server start: reload persisted jobs; dead running workers are
    marked interrupted and auto-resumed once (checkpoints reused)."""
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    recovered = []
    for f in sorted(JOBS_DIR.glob("*.json")):
        try:
            job = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        JOBS[job["id"]] = job
        if job.get("status") == "running" and not _pid_alive(job.get("worker_pid")):
            snap = _checkpoint_progress(job)
            if snap:
                job["progress"] = {**(job.get("progress") or {}), **snap}
            job.setdefault("log", []).append(
                "RECOVERED: video worker/server stopped (crash/OOM); "
                "progress restored from progress.json, completed scenes are checkpointed.")
            attempts = int(job.get("auto_restarts") or 0)
            script = job.get("script") or ""
            # A full job persisted by an older build would recompute a
            # new-format checkpoint and regenerate everything without a
            # preview approval - never auto-resume it. Previous videos
            # routes it honestly (reuse if current, else preview first).
            old_full_job = (not job.get("preview_only")
                            and job.get("build") not in CURRENT_CHECKPOINT_BUILDS)
            if old_full_job:
                job.setdefault("log", []).append(
                    "NOT auto-resumed: this job was started by an older "
                    "build; old scenes are not reused (shot plan changed "
                    "in .66). Use Previous videos -> Start fresh preview, "
                    "or Resume if its checkpoint is current-format.")
            if auto_resume and attempts < 1 and script and Path(script).exists() and not old_full_job:
                job["auto_restarts"] = attempts + 1
                job["status"] = "running"
                job["progress"] = {**(job.get("progress") or {}),
                                   "stage": "Recovered - auto-resuming (done scenes reused)"}
                save_job(job)
                _spawn_worker(job)
                recovered.append(job["id"])
            else:
                job["status"] = "error"
                job["progress"] = {**(job.get("progress") or {}),
                    "stage": "Interrupted - resume from Previous videos",
                    "detail": ("Older-build job not auto-resumed (old scenes "
                               "not reused); use the Previous videos button "
                               "for this video." if old_full_job else
                               "Worker stopped; completed scenes are "
                               "checkpointed and will be reused.")}
                save_job(job)
    return recovered

def _spawn_worker(job):
    env = dict(os.environ)
    # MPS: allow using more unified memory instead of aborting the process.
    env.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    log_path = JOBS_DIR / f"{job['id']}.worker.log"
    fh = open(log_path, "ab")
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--worker", job["id"]],
        cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT,
        start_new_session=True)
    _PROCS[job["id"]] = proc
    job["worker_pid"] = proc.pid
    save_job(job)
    def watch():
        rc = proc.wait()
        fh.close()
        cur = load_job(job["id"]) or job
        if cur.get("status") == "running":
            snap = _checkpoint_progress(cur)
            if snap:
                cur["progress"] = {**(cur.get("progress") or {}), **snap}
            attempts = int(cur.get("auto_restarts") or 0)
            cur.setdefault("log", []).append(
                f"Worker exited rc={rc} (crash/OOM?) - server stayed up; "
                "progress saved, completed scenes checkpointed.")
            if attempts < 1 and cur.get("script") and Path(cur["script"]).exists():
                cur["auto_restarts"] = attempts + 1
                cur["progress"] = {**(cur.get("progress") or {}),
                                   "stage": "Worker crashed - auto-resuming once (done scenes reused)"}
                save_job(cur); _spawn_worker(cur)
            else:
                cur["status"] = "error"
                cur["progress"] = {**(cur.get("progress") or {}),
                    "stage": "Interrupted - resume from Previous videos",
                    "detail": f"Worker exited rc={rc}; done scenes will be reused."}
                save_job(cur)
    threading.Thread(target=watch, daemon=True).start()
    return proc

def run_worker(job_id) -> int:
    job = load_job(job_id)
    if not job:
        print(f"unknown video job {job_id}"); return 2
    def log(m):
        cur = load_job(job_id) or job
        cur.setdefault("log", []).append(str(m))
        cur["log"] = cur["log"][-400:]
        save_job(cur)
        print(m, flush=True)
    def emit(snap):
        cur = load_job(job_id) or job
        cur["progress"] = snap
        if snap.get("log_file"):
            cur["checkpoint"] = str(Path(snap["log_file"]).parent)
        save_job(cur)
    try:
        result = make_video(
            job["script"], DATA / f"{job_id}.mp4", duration=float(job["duration"]),
            aspect=job["aspect"], preset=job["preset"],
            subtitles=bool(job["subtitles"]), music=bool(job.get("music", True)),
            model=job.get("model") or DEFAULT_MODEL_KEY,
            checkpoint_root=job.get("checkpoint_root") or None,
            preview_only=bool(job.get("preview_only")),
            log=log, progress_emit=emit)
        cur = load_job(job_id) or job
        cur["result"] = result; cur["status"] = "done"; save_job(cur)
        return 0
    except Exception as exc:
        cur = load_job(job_id) or job
        cur.setdefault("log", []).append("ERROR: " + str(exc))
        cur["progress"] = {**(cur.get("progress") or {}),
                           "stage": "Error", "detail": str(exc)[:300]}
        cur["status"] = "error"; save_job(cur)
        return 1

def start_job(script, duration, aspect, preset, subtitles, label="", music=True, model=DEFAULT_MODEL_KEY, preview_only=False, checkpoint_root=None):
    DATA.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    job = {"id": job_id, "status": "running", "script": str(script),
           "duration": float(duration), "aspect": aspect, "preset": preset,
           "subtitles": bool(subtitles), "music": bool(music), "model": model,
           "preview_only": bool(preview_only), "auto_restarts": 0,
           "build": BUILD,
           "checkpoint_root": str(checkpoint_root) if checkpoint_root else None,
           "log": [label or f"Received {Path(script).name}"],
           "result": None,
           "progress": {"percent": 0, "stage": "Received script", "scene": 0,
                        "scenes": 0, "elapsed": "0:00", "eta": "estimating…",
                        "detail": Path(script).name}}
    save_job(job)
    _spawn_worker(job)
    return job_id

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/api/health":
            self._send(200, {"ok": True, "build": BUILD, "jobs": len(JOBS), "worker_isolated": True})
        elif self.path.split("?")[0] in ("/", "/index.html"):
            self._send(200, PAGE.replace("BUILD", BUILD), "text/html; charset=utf-8")
        elif self.path.split("?")[0] == "/api/previous":
            try:
                self._send(200, {"previous": previous_videos()})
            except Exception as exc:
                self._send(500, {"error": f"Could not list previous videos: {exc}"})
        elif self.path.startswith("/api/checkpoint-preview/"):
            ck = Path(self.path.split("?")[0].rsplit("/", 1)[-1]).name
            f = DATA / "video-checkpoints" / ck / "preview-000.jpg"
            self._send(200, f.read_bytes(), "image/jpeg") if f.exists() else self._send(404, {"error": "no preview"})
        elif self.path.startswith("/api/job/"):
            job = load_job(self.path.split("?")[0].rsplit("/", 1)[-1])
            self._send(200 if job else 404, job or {"error": "unknown job - open Previous videos to resume"})
        elif self.path.startswith(("/api/preview/", "/api/log/")):
            parts = self.path.split("?")[0].strip("/").split("/")
            job = load_job(parts[2]) if len(parts) > 2 else None
            log_file = (job or {}).get("progress", {}).get("log_file", "")
            base = Path(log_file).parent if log_file else None
            name = Path(parts[3]).name if len(parts) > 3 else "video.log"
            f = base / name if base else None
            if f and f.exists() and f.parent == base:
                self._send(200, f.read_bytes(),
                           "image/jpeg" if name.endswith(".jpg") else "text/plain; charset=utf-8")
            else:
                self._send(404, {"error": "not ready"})
        elif self.path.startswith("/api/video/"):
            _jid = self.path.split("?")[0].rsplit("/", 1)[-1]
            _res = (load_job(_jid) or {}).get("result") or {}
            f = Path(_res["output"]) if _res.get("preview_only") and _res.get("output") else DATA / (_jid + ".mp4")
            self._send(200, f.read_bytes(), "video/mp4") if f.exists() else self._send(404, {"error": "not ready"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] == "/api/resume":
            try:
                payload = json.loads(self.rfile.read(
                    int(self.headers.get("Content-Length", 0))) or b"{}")
            except Exception:
                payload = {}
            code, body = resume_checkpoint(payload.get("checkpoint"))
            self._send(code, body)
            return
        if self.path.split("?")[0] == "/api/preview":
            DATA.mkdir(parents=True, exist_ok=True)
            fields, files = _multipart(self)
            if "file" not in files or not files["file"][1]:
                self._send(400, {"error": "No script file received. Choose the .docx in step 1."})
                return
            name, data = files["file"]; name = Path(name or "script.docx").name
            script = DATA / f"{uuid.uuid4().hex[:12]}-{name}"; script.write_bytes(data)
            try:
                duration = float(fields.get("duration") or 120)
            except ValueError:
                duration = 120.0
            job_id = start_job(script, duration, fields.get("aspect") or DEFAULT_ASPECT,
                               fields.get("preset") or DEFAULT_PRESET,
                               fields.get("subtitles", "1") == "1",
                               music=fields.get("music", "1") == "1",
                               model=fields.get("model") or DEFAULT_MODEL_KEY,
                               preview_only=True,
                               label=f"Preview shot for {name} (one shot only, then approve)")
            self._send(200, {"job": job_id, "preview": True})
            return
        if self.path.split("?")[0] != "/api/make":
            self._send(404, {"error": "not found"})
            return
        DATA.mkdir(parents=True, exist_ok=True)
        fields, files = _multipart(self)
        if "file" not in files or not files["file"][1]:
            self._send(400, {"error": "No script file received. Choose the .docx "
                                      "in step 1, then press Make again."})
            return
        name, data = files["file"]
        name = Path(name or "script.docx").name
        script = DATA / f"{uuid.uuid4().hex[:12]}-{name}"
        script.write_bytes(data)
        try:
            duration = float(fields.get("duration") or 120)
        except ValueError:
            self._send(400, {"error": "Video length must be a number of seconds."})
            return
        if not 10 <= duration <= 1800:
            self._send(400, {"error": "Video length must be between 10 and 1800 seconds."})
            return
        preset = fields.get("preset") or DEFAULT_PRESET
        if preset not in PRESETS:
            self._send(400, {"error": f"Unknown speed preset {preset!r}."})
            return
        if fields.get("preview_approved") != "1" and fields.get("skip_preview") != "1":
            self._send(400, {"error": "Preview approval gate: first press 'Plan + preview one shot', "
                                      "watch the preview shot, then approve. (Or tick 'Skip preview gate' "
                                      "to generate the full video without checking - not recommended.)"})
            return
        job_id = start_job(script, duration, fields.get("aspect") or DEFAULT_ASPECT,
                           preset, fields.get("subtitles", "1") == "1",
                           music=fields.get("music", "1") == "1",
                           model=fields.get("model") or DEFAULT_MODEL_KEY,
                           label=f"Received {name}")
        self._send(200, {"job": job_id})


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Telugu .docx -> real-motion AI video (not cartoon)")
    p.add_argument("script", nargs="?")
    p.add_argument("--duration", type=float, default=120)
    p.add_argument("--minutes", type=float)
    p.add_argument("--aspect", default=DEFAULT_ASPECT, choices=list(ASPECTS))
    p.add_argument("--model", default=DEFAULT_MODEL_KEY, help="wan2.2-5b (default) / wan-14b / wan-1.3b draft / ltx / cogvideox-5b or HF id")
    p.add_argument("--preset", default=DEFAULT_PRESET, choices=list(PRESETS),
                   help="fast/balanced (default)/quality speed-quality preset")
    p.add_argument("--no-subtitles", action="store_true")
    p.add_argument("--preview-shot", action="store_true", help="generate ONE preview shot only (approval gate)")
    p.add_argument("--no-llm-plan", action="store_true", help="keyword scene plan instead of local LLM")
    p.add_argument("--no-music", action="store_true", help="disable background music under narration")
    p.add_argument("--out", default="")
    p.add_argument("--web", action="store_true")
    p.add_argument("--worker", default="", help="run one persisted video job (internal)")
    p.add_argument("--port", type=int, default=8770)
    args = p.parse_args(argv)
    if args.worker:
        return run_worker(args.worker)
    print(f"Telugu Real-Motion Video {BUILD}")
    if args.web or not args.script:
        import webbrowser
        DATA.mkdir(parents=True, exist_ok=True)
        rec = recover_jobs(auto_resume=True)
        if rec: print(f"Recovered/auto-resumed video job(s): {rec}")
        print(f"Web UI: http://127.0.0.1:{args.port} (leave open, Ctrl+C to stop)")
        try:
            webbrowser.open(f"http://127.0.0.1:{args.port}")
        except Exception:
            pass
        ThreadingHTTPServer.allow_reuse_address = True
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
        return 0
    out = args.out or str(Path(args.script).with_suffix("").with_name(Path(args.script).stem + "-video.mp4"))
    make_video(args.script, out, duration=(args.minutes * 60 if args.minutes else args.duration),
               aspect=args.aspect, model=args.model, preset=args.preset, subtitles=not args.no_subtitles, music=not args.no_music, log=print, preview_only=args.preview_shot, use_llm_plan=not args.no_llm_plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
