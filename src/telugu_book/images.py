"""Local image generation via diffusers.

Optional and failure-isolated: if diffusers/torch or the model is
missing, or generation fails for one scene, that image is skipped (any
previous image is kept by the pipeline) and the book continues.

Modern distilled DiT presets (Z-Image-Turbo, FLUX.2-klein, Qwen-Image)
need very different settings from SDXL and mostly do not accept a
negative prompt.  Routing/settings therefore live in one place here,
keyed by model id, so the Web UI presets and custom model ids behave
predictably.  No negative prompt is ever passed to a model family that
does not support one; for those models the positive Hindu-authentic
scene prompt/style carries the specification (a long "no mosque, no
church..." list would only prime the wrong objects).
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path


class ImageGenerationError(RuntimeError):
    pass


class ImageBackendError(ImageGenerationError):
    """The image model itself could not be loaded.

    Distinct from a single image failing: retrying the load for every
    remaining verse would repeat the same download/load failure (and an
    LLM scene-prompt call) dozens of times, so the pipeline stops
    attempting new images after the first backend failure while still
    reusing/keeping any already-checkpointed images.
    """


# Bump when prompts/settings/style change: Resume then regenerates
# cover/scene images once while reusing OCR/correction/verse text.
IMAGE_QUALITY_VERSION = "hindu-miniature-dit-presets-v4"

# Only sent to pipelines that support a negative prompt (SDXL/SD and
# Qwen-Image).  The other-religion exclusions stop the mixed-religion
# look Sarat reported; Buddhist/Jain elements are excluded unless the
# source scene itself requires them (the positive prompt says so).
NEGATIVE_PROMPT = (
    "cartoon, CGI, 3d render, photograph, plastic or waxy skin, "
    "artificial, fabricated, deformed hands, deformed faces, extra "
    "fingers, extra limbs, duplicate people, crowd, modern clothing, "
    "smartphone, text, letters, watermark, logo, low resolution, "
    "blurry, oversaturated, noisy, mosque, minaret, church, cathedral, "
    "cross, crescent, stained glass, hijab, burqa, priest robe, angel "
    "wings, Middle Eastern clothing, Middle Eastern architecture, "
    "Buddhist monk robes, Buddhist statue, Jain monk robes, Jain statue"
)


@dataclass(frozen=True)
class ImageModelSettings:
    pipeline_name: str
    steps: int
    guidance_scale: float | None
    use_negative_prompt: bool = False
    true_cfg_scale: float | None = None
    max_sequence_length: int | None = None
    dtype_kind: str = "bf16"  # bf16 for DiT models, fp16 for SD/SDXL
    dpmpp_karras: bool = False

    def describe(self, model: str) -> str:
        parts = [f"model {model}", f"pipeline {self.pipeline_name}",
                 f"{self.steps} steps"]
        if self.true_cfg_scale is not None:
            parts.append(f"true_cfg_scale {self.true_cfg_scale:g}")
        elif self.guidance_scale is not None:
            parts.append(f"guidance {self.guidance_scale:g}")
        if self.dpmpp_karras:
            parts.append("DPM++ Karras")
        return ", ".join(parts)


def image_model_settings(model: str) -> ImageModelSettings:
    """Pipeline + sampling settings for a preset or custom model id."""
    name = (model or "").strip().lower()
    if "z-image" in name or "zimage" in name:
        # Distilled: 9 steps in the official example (8 DiT forwards),
        # guidance 0, no negative prompt.
        return ImageModelSettings("ZImagePipeline", 9, 0.0)
    if "flux.2-klein" in name or "flux2-klein" in name or "flux2klein" in name:
        return ImageModelSettings("Flux2KleinPipeline", 4, 1.0)
    if "qwen-image" in name or "qwenimage" in name:
        return ImageModelSettings(
            "QwenImagePipeline", 50, None, use_negative_prompt=True,
            true_cfg_scale=4.0)
    if "flux" in name:
        if "schnell" in name:
            return ImageModelSettings(
                "FluxPipeline", 4, 0.0, max_sequence_length=256)
        return ImageModelSettings(
            "FluxPipeline", 28, 3.5, max_sequence_length=512)
    if "xl" in name:
        return ImageModelSettings(
            "StableDiffusionXLPipeline", 40, 6.0,
            use_negative_prompt=True, dtype_kind="fp16",
            dpmpp_karras=True)
    if "stable-diffusion" in name or name.startswith("sd-") or "/sd" in name:
        return ImageModelSettings(
            "StableDiffusionPipeline", 40, 6.0,
            use_negative_prompt=True, dtype_kind="fp16",
            dpmpp_karras=True)
    # Unknown custom model: let diffusers resolve the pipeline class
    # from the model repo.  Call kwargs are filtered to the pipeline's
    # accepted signature at generation time.
    return ImageModelSettings(
        "DiffusionPipeline", 40, 6.0, use_negative_prompt=True,
        dtype_kind="fp16")


def _missing_pipeline_message(model: str, pipeline_name: str) -> str:
    return (
        f"Local image packages are too old for {model}: diffusers does "
        f"not provide {pipeline_name}. Update the image packages through "
        "the existing setup flow, then Resume or Regenerate images; the "
        "existing book/images are kept and no text is regenerated."
    )


def image_backend_available(model: str | None = None) -> tuple[bool, str]:
    try:
        import diffusers
        import torch  # noqa: F401
    except ImportError as exc:
        return False, (
            f"local image packages not installed ({exc.name}); update "
            "the image packages through the existing setup flow, then "
            "Resume or Regenerate images"
        )
    if model:
        settings = image_model_settings(model)
        if getattr(diffusers, settings.pipeline_name, None) is None:
            return False, _missing_pipeline_message(
                model, settings.pipeline_name)
        return True, (
            f"diffusers + torch available ({settings.pipeline_name} "
            f"for {model})")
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


class LocalImageGenerator:
    def __init__(self, model: str, size: int = 1024, style: str = ""):
        self.model = model
        self.size = size
        self.style = style
        self.settings = image_model_settings(model)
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

    def _device_and_dtype(self, torch):
        if torch.backends.mps.is_available():  # Apple Silicon
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            return "cpu", torch.float32
        dtype = (torch.bfloat16 if self.settings.dtype_kind == "bf16"
                 else torch.float16)
        return device, dtype

    def _load(self):
        if self._pipe is not None:
            return self._pipe
        if self._load_error is not None:
            raise self._load_error
        available, detail = image_backend_available(self.model)
        if not available:
            self._load_error = ImageBackendError(detail)
            raise self._load_error
        import diffusers
        import torch

        cls = getattr(diffusers, self.settings.pipeline_name, None)
        if cls is None:  # checked above; keep the error exact anyway
            self._load_error = ImageBackendError(_missing_pipeline_message(
                self.model, self.settings.pipeline_name))
            raise self._load_error
        device, dtype = self._device_and_dtype(torch)
        try:
            pipe = cls.from_pretrained(
                self.model, torch_dtype=dtype,
                **self._load_kwargs(dtype is torch.float16))
        except Exception as exc:
            self._load_error = ImageBackendError(
                f"Could not load local image model {self.model!r}: {exc}. "
                "Download it once while online, then it works offline. "
                "The existing book/images are kept."
            )
            raise self._load_error from exc
        if self.settings.dpmpp_karras:
            # DPM++ with Karras sigmas generally gives cleaner SDXL
            # detail. Keep the default scheduler if a custom
            # pipeline/scheduler cannot be converted.
            try:
                from diffusers import DPMSolverMultistepScheduler

                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config,
                    algorithm_type="dpmsolver++",
                    use_karras_sigmas=True,
                )
            except Exception:
                pass
        # Memory helpers for large DiT models on MPS; harmless if a
        # pipeline does not support one of them.
        for helper in ("enable_attention_slicing", "enable_vae_tiling"):
            try:
                getattr(pipe, helper)()
            except Exception:
                pass
        moved = pipe.to(device)
        self._pipe = moved if moved is not None else pipe
        return self._pipe

    def _call_kwargs(self, pipe, scene_prompt: str,
                     width: int, height: int) -> dict:
        prompt = (f"{scene_prompt}, {self.style}"
                  if self.style else scene_prompt)
        kwargs: dict = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": self.settings.steps,
        }
        if self.settings.guidance_scale is not None:
            kwargs["guidance_scale"] = self.settings.guidance_scale
        if self.settings.use_negative_prompt:
            kwargs["negative_prompt"] = NEGATIVE_PROMPT
        if self.settings.true_cfg_scale is not None:
            kwargs["true_cfg_scale"] = self.settings.true_cfg_scale
        if self.settings.max_sequence_length is not None:
            kwargs["max_sequence_length"] = self.settings.max_sequence_length
        # Generic/custom pipelines may accept a subset; never pass an
        # argument the pipeline does not declare (in particular, no
        # negative_prompt to Z-Image/FLUX-family models).
        try:
            params = inspect.signature(pipe.__call__).parameters
        except (TypeError, ValueError):
            return kwargs
        if any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in params.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in params}

    def generate(self, scene_prompt: str, output_path: Path,
                 width: int | None = None, height: int | None = None) -> Path:
        pipe = self._load()
        try:
            result = pipe(**self._call_kwargs(
                pipe, scene_prompt,
                width or self.size, height or self.size))
            image = result.images[0]
        except ImageGenerationError:
            raise
        except Exception as exc:
            raise ImageGenerationError(str(exc)) from exc
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".tmp.png")
        try:
            image.save(tmp)
            tmp.replace(output_path)  # atomic: never a half image
        finally:
            if tmp.exists():
                tmp.unlink()
        return output_path
