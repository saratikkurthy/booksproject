"""Optional LOCAL AI photoreal scene images / video clips (diffusers).

Nothing here runs unless torch+diffusers are installed (run with --ai once)
and the user picks visual=ai (or visual=real and no photos exist).  Model
presets match the Telugu Book tool already on Sarat's Mac.  First use
downloads the model (tens of GB) -- never silently: availability + size are
reported in the Web UI / log before generation.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

IMAGE_PRESETS = {
    "z-image": ("Tongyi-MAI/Z-Image-Turbo", "Z-Image-Turbo · ~33 GB first download · 9 steps"),
    "flux2-klein": ("black-forest-labs/FLUX.2-klein-4B", "FLUX.2-klein-4B · ~24 GB · 4 steps"),
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", "SDXL base · ~7 GB · 40 steps"),
}
DEFAULT_IMAGE_MODEL = "Tongyi-MAI/Z-Image-Turbo"

PHOTOREAL_SUFFIX = (
    "photorealistic film still, shot on a cinema camera with a 35mm lens, "
    "natural skin texture and fabric detail, real Indian village setting, "
    "authentic Hindu clothing and architecture where relevant, golden "
    "natural light, shallow depth of field, detailed environment, "
    "cinematic colour grading, no text, no watermark")
NEGATIVE = (
    "cartoon, animation, anime, illustration, painting, drawing, CGI, "
    "3d render, plastic skin, waxy, deformed hands, deformed faces, extra "
    "fingers, extra limbs, duplicate people, text, letters, watermark, "
    "logo, blurry, low resolution, oversaturated")

# Telugu scene words -> English visual elements for the image prompt.
KEYWORDS = {
    "ఆలయం": "ancient South Indian Hindu temple with carved stone gopuram",
    "గుడి": "small Hindu temple", "నది": "wide calm river at dawn",
    "సరస్సు": "still lake", "సముద్రం": "sea shore", "అడవి": "dense green forest",
    "గ్రామం": "small Indian village with tiled-roof houses",
    "పొలం": "green paddy fields", "కొండ": "green hills",
    "పర్వతం": "mountains", "సూర్యోదయం": "sunrise golden light",
    "ఉదయం": "early morning light", "సాయంత్రం": "evening dusk light",
    "రాత్రి": "night scene under stars", "చీకటి": "dark night",
    "నక్షత్రాలు": "starry sky", "చంద్రుడు": "full moon",
    "దీపం": "clay oil lamp flame close-up", "దీపాలు": "rows of clay oil lamps",
    "అమ్మమ్మ": "kind elderly Indian grandmother in a cotton saree",
    "అమ్మాయి": "young Indian girl in a traditional dress",
    "అబ్బాయి": "young Indian boy", "పిల్లలు": "Indian children",
    "రాజు": "Indian king in royal traditional attire",
    "రాణి": "Indian queen in a silk saree with gold jewellery",
    "ఋషి": "Hindu sage with rudraksha mala in a forest hermitage",
    "స్వామి": "Hindu deity shrine with flowers and lamps",
    "కృష్ణుడు": "Lord Krishna with peacock feather and flute",
    "రాముడు": "Lord Rama with bow", "శివుడు": "Lord Shiva in meditation",
    "వర్షం": "monsoon rain", "పక్షులు": "birds flying in morning sky",
    "పూలు": "marigold and lotus flowers", "చెట్టు": "large banyan tree",
    "ఇల్లు": "traditional Indian home courtyard",
    "బడి": "village school", "గురువు": "wise teacher with students",
    "యుద్ధం": "ancient battlefield at dawn", "గుర్రం": "horse",
    "ఏనుగు": "temple elephant with decorations",
    "దీపావళి": "Diwali night with hundreds of oil lamps",
    "పండుగ": "Indian festival celebration with flowers and lamps",
}


def build_prompt(visual: str, narration: str, style: str = "cinematic") -> str:
    """Photoreal English prompt from Telugu visual note + narration keywords."""
    parts: list[str] = []
    # English visual note written by the user is used verbatim first.
    if visual and sum(c.isascii() and c.isalpha() for c in visual) >= 8:
        parts.append(visual.strip())
    text = f"{visual} {narration}"
    for te, en in KEYWORDS.items():
        if te in text and en not in parts:
            parts.append(en)
    if not parts:
        parts.append("peaceful South Indian village landscape at golden hour, "
                     "temple tower in the distance, river and green fields")
    mood = {"night": "moonlit night, deep blue tones",
            "nature": "fresh green morning light",
            "temple": "warm temple-lamp golden light",
            "minimal": "soft diffused daylight"}.get(style, "cinematic golden-hour light")
    return ", ".join(parts[:5]) + f", {mood}, {PHOTOREAL_SUFFIX}"


def _settings(model: str):
    name = (model or "").lower()
    if "z-image" in name or "zimage" in name:
        return "ZImagePipeline", 9, 0.0, False, "bf16"
    if "flux.2-klein" in name or "flux2" in name:
        return "Flux2KleinPipeline", 4, 1.0, False, "bf16"
    if "qwen-image" in name:
        return "QwenImagePipeline", 50, None, True, "bf16"
    if "flux" in name:
        return "FluxPipeline", 28, 3.5, False, "bf16"
    if "xl" in name:
        return "StableDiffusionXLPipeline", 40, 6.0, True, "fp16"
    return "DiffusionPipeline", 40, 6.0, True, "fp16"


def available(model: str | None = None) -> tuple[bool, str]:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return False, ("local AI image packages not installed "
                       "(run ./run.sh --ai on Mac / .\\run.bat --ai on Windows once)")
    if model:
        pipe_name = _settings(model)[0]
        if getattr(diffusers, pipe_name, None) is None:
            return False, f"diffusers too old for {model} (no {pipe_name}); re-run with --ai to update"
    return True, "local AI image generation available (diffusers + torch)"


class PhotorealGenerator:
    """Loads the local diffusers pipeline once, generates scene stills."""

    def __init__(self, model: str = DEFAULT_IMAGE_MODEL):
        self.model = IMAGE_PRESETS.get(model, (model, ""))[0]
        self._pipe = None

    def _load(self, log):
        if self._pipe is not None:
            return self._pipe
        ok, detail = available(self.model)
        if not ok:
            raise RuntimeError(detail)
        import torch
        import diffusers
        pipe_name, _steps, _g, _neg, dtype_kind = _settings(self.model)
        cls = getattr(diffusers, pipe_name)
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        dtype = torch.bfloat16 if dtype_kind == "bf16" else torch.float16
        if device == "cpu":
            dtype = torch.float32
        log(f"Loading local AI image model {self.model} on {device} "
            "(first time downloads the model -- can take a while)…")
        kwargs = {"torch_dtype": dtype}
        if dtype_kind == "fp16" and self.model == "stabilityai/stable-diffusion-xl-base-1.0":
            kwargs["variant"] = "fp16"
        pipe = cls.from_pretrained(self.model, **kwargs)
        pipe = pipe.to(device)
        for fn in ("enable_attention_slicing", "enable_vae_slicing"):
            try:
                getattr(pipe, fn)()
            except Exception:
                pass
        self._pipe = pipe
        return pipe

    def generate(self, prompt: str, out_path: Path, width: int, height: int,
                 seed: int, log=lambda m: None) -> Path:
        import inspect
        pipe = self._load(log)
        _name, steps, guidance, use_negative, _dtype = _settings(self.model)
        # generate at a model-friendly size, pipeline cover-crops later
        gw = 1024 if width >= height else 768
        gh = 768 if width >= height else 1024
        if width == height:
            gw = gh = 1024
        kwargs = {"prompt": prompt, "width": gw, "height": gh,
                  "num_inference_steps": steps}
        params = inspect.signature(pipe.__call__).parameters
        if guidance is not None and "guidance_scale" in params:
            kwargs["guidance_scale"] = guidance
        if use_negative and "negative_prompt" in params:
            kwargs["negative_prompt"] = NEGATIVE
        try:
            import torch
            kwargs["generator"] = torch.Generator(
                device=str(getattr(pipe, "device", "cpu"))).manual_seed(seed)
        except Exception:
            pass
        log(f"AI photoreal scene image ({steps} steps): {prompt[:110]}…")
        image = pipe(**kwargs).images[0]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path)
        return out_path


# ---- optional local AI *video* model (experimental, heavy) ----
VIDEO_PIPELINES = ("LTXPipeline", "WanPipeline", "CogVideoXPipeline",
                   "HunyuanVideoPipeline")


def video_available(model: str = "") -> tuple[bool, str]:
    if not model:
        return False, "no AI video model selected"
    try:
        import diffusers
        import torch  # noqa: F401
    except Exception:
        return False, "local AI packages not installed (run with --ai once)"
    names = [n for n in VIDEO_PIPELINES if getattr(diffusers, n, None)]
    if not names:
        return False, "installed diffusers has no LTX/Wan/CogVideoX/Hunyuan video pipeline"
    return True, f"AI video pipelines present: {', '.join(names)} (model {model})"


def generate_clip(model: str, prompt: str, out_mp4: Path, seconds: float,
                  width: int, height: int, log=lambda m: None) -> Path:
    """Try a local image/text-to-video model; raises on any failure so the
    pipeline can fall back to photoreal still + cinematic camera motion."""
    ok, detail = video_available(model)
    if not ok:
        raise RuntimeError(detail)
    import diffusers
    import torch
    name = model.lower()
    cls_name = ("LTXPipeline" if "ltx" in name else
                "WanPipeline" if "wan" in name else
                "CogVideoXPipeline" if "cogvideo" in name else
                "HunyuanVideoPipeline" if "hunyuan" in name else None)
    if cls_name is None or getattr(diffusers, cls_name, None) is None:
        raise RuntimeError(f"unknown AI video model {model!r}; use an LTX/Wan/CogVideoX/Hunyuan model id")
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    log(f"Loading local AI video model {model} on {device} (heavy, first download is large)…")
    pipe = getattr(diffusers, cls_name).from_pretrained(
        model, torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32).to(device)
    frames_n = max(25, int(seconds * 24))
    result = pipe(prompt=prompt + ", " + PHOTOREAL_SUFFIX,
                  negative_prompt=NEGATIVE, num_frames=frames_n,
                  width=min(width, 832), height=min(height, 832))
    frames = result.frames[0]
    from diffusers.utils import export_to_video
    export_to_video(frames, str(out_mp4), fps=24)
    return out_mp4


def photos_in(folder: str | Path | None) -> list[Path]:
    """User photos for scenes: explicit folder, else ./photos if present."""
    candidates = []
    if folder:
        candidates.append(Path(folder))
    candidates.append(ROOT / "photos")
    env = os.environ.get("TELUGU_VIDEO_PHOTOS")
    if env:
        candidates.append(Path(env))
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for d in candidates:
        if d and d.is_dir():
            hits = sorted(p for p in d.iterdir() if p.suffix.lower() in exts)
            if hits:
                return hits
    return []
