"""Local image generation (Stable Diffusion via diffusers).

Optional and failure-isolated: if diffusers/torch or the model is missing,
or generation fails for a verse, that image is skipped and the book
continues. Generated images are cached by the pipeline and never
regenerated on resume.
"""
from __future__ import annotations

from pathlib import Path


class ImageGenerationError(RuntimeError):
    pass


class ImageBackendError(ImageGenerationError):
    """The image model itself could not be loaded.

    Distinct from a single image failing: retrying the load for every
    remaining verse would repeat the same download/load failure (and an
    LLM scene-prompt call) dozens of times, so the pipeline stops
    attempting new images after the first backend failure while still
    reusing any already-checkpointed images.
    """


def image_backend_available() -> tuple[bool, str]:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        return False, (
            f"local image packages not installed ({exc.name}); "
            "pip install -r requirements-images.txt"
        )
    return True, "diffusers + torch available"


def should_generate(
    verse_index_in_book: int,
    is_first_in_chapter: bool,
    frequency: str,
    every: int,
) -> bool:
    if frequency in {"chapter", "section"}:
        return is_first_in_chapter
    if frequency == "scene":
        # Muse-style: a picture at a suitable early scene, then about
        # every N verses (default 12), not one per chapter/verse.
        return verse_index_in_book % max(1, every) == 4 % max(1, every)
    return (verse_index_in_book - 1) % every == 0


IMAGE_QUALITY_VERSION = "miniature-dpmpp-karras-28-guidance-6.5-v3"


class LocalImageGenerator:
    def __init__(self, model: str, size: int = 1024, style: str = ""):
        self.model = model
        self.size = size
        self.style = style
        self._pipe = None
        self._load_error: ImageBackendError | None = None

    def _load_kwargs(self, is_float16: bool) -> dict:
        # The default SDXL repo publishes an fp16 variant; without it,
        # from_pretrained downloads the full-precision weights (~twice
        # the size) even though inference runs in float16. Only apply
        # this to the known repo -- a custom model may have no fp16
        # variant to download.
        if is_float16 and self.model == "stabilityai/stable-diffusion-xl-base-1.0":
            return {"variant": "fp16", "use_safetensors": True}
        return {}

    def _load(self):
        if self._pipe is not None:
            return self._pipe
        if self._load_error is not None:
            raise self._load_error
        available, detail = image_backend_available()
        if not available:
            self._load_error = ImageBackendError(detail)
            raise self._load_error
        import torch
        from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

        if torch.backends.mps.is_available():  # Apple Silicon
            device, dtype = "mps", torch.float16
        elif torch.cuda.is_available():
            device, dtype = "cuda", torch.float16
        else:
            device, dtype = "cpu", torch.float32
        cls = StableDiffusionXLPipeline if "xl" in self.model.lower() else StableDiffusionPipeline
        try:
            pipe = cls.from_pretrained(
                self.model, torch_dtype=dtype,
                **self._load_kwargs(dtype is torch.float16))
        except Exception as exc:
            self._load_error = ImageBackendError(
                f"Could not load local image model {self.model!r}: {exc}. "
                "Download it once while online, then it works offline."
            )
            raise self._load_error from exc
        # DPM++ with Karras sigmas generally gives cleaner SDXL detail
        # in fewer steps than the default scheduler. Keep the default
        # if a custom pipeline/scheduler cannot be converted.
        try:
            from diffusers import DPMSolverMultistepScheduler

            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                algorithm_type="dpmsolver++",
                use_karras_sigmas=True,
            )
        except Exception:
            pass
        self._pipe = pipe.to(device)
        return self._pipe

    def generate(self, scene_prompt: str, output_path: Path,
                 width: int | None = None, height: int | None = None) -> Path:
        pipe = self._load()
        prompt = f"{scene_prompt}, {self.style}" if self.style else scene_prompt
        try:
            result = pipe(
                prompt=prompt,
                negative_prompt=(
                    "cartoon, CGI, 3d render, photograph, plastic or waxy skin, "
                    "artificial, fabricated, deformed "
                    "hands, deformed faces, extra fingers, extra limbs, "
                    "duplicate people, crowd, modern clothing, smartphone, "
                    "text, letters, watermark, logo, low resolution, blurry, "
                    "oversaturated, noisy"
                ),
                width=width or self.size,
                height=height or self.size,
                num_inference_steps=28,
                guidance_scale=6.5,
            )
            image = result.images[0]
        except Exception as exc:
            raise ImageGenerationError(str(exc)) from exc
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".tmp.png")
        image.save(tmp)
        tmp.replace(output_path)  # atomic: a crash never leaves a half image
        return output_path
