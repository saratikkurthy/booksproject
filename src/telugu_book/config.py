from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@dataclass
class Config:
    """All runtime options. Defaults target an M2 Max / 64 GB Mac."""

    input_pdf: Path | None = None
    output_dir: Path = Path("output")
    output_name: str = "telugu-book"
    title: str | None = None
    pages: str | None = None  # e.g. "1-2" or "1-5,9"
    dpi: int = 300

    ocr: bool = True
    ocr_langs: str = "san+hin"
    ocr_correction: bool = True
    preprocess: bool = True
    split_spreads: str = "auto"  # auto | always | never

    llm_backend: str = "ollama"  # ollama | llamacpp
    llm_model: str = "qwen2.5:32b-instruct-q4_K_M"
    llm_url: str = "http://127.0.0.1:11434"
    llm_timeout: int = 900
    llm_retries: int = 3
    # Explicit model switch inside an existing job (web "Process more
    # pages"): completed correction/verse checkpoints made with one of
    # these previous models are kept as-is, and only new or unfinished
    # work uses llm_model. Without this, changing the model would
    # fingerprint-invalidate every completed verse and redo hours of work.
    keep_completed_on_model_change: bool = False
    previous_llm_models: tuple[str, ...] = ()

    images: bool = True
    image_frequency: str = "chapter"  # chapter | verse (section = chapter alias)
    image_every: int = 1
    image_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    image_size: int = 1024
    image_style: str = (
        "photorealistic cinematic film still, 85mm lens, sharp focus, natural human proportions, realistic skin texture, detailed faces and hands, authentic ancient Indian clothing and setting, rich natural colour, soft golden daylight, shallow depth of field, no text, no letters, no watermark"
    )

    summary_min_words: int | None = None
    show_devanagari: bool = False
    telugu_font: str = "Noto Sans Telugu"
    devanagari_font: str = "Noto Sans Devanagari"

    resume: bool = True
    retry_failed: bool = False
    ocr_only: bool = False
    max_verses: int | None = None

    def validate(self) -> None:
        if self.split_spreads not in {"auto", "always", "never"}:
            raise ValueError("--split-spreads must be auto, always or never")
        if self.image_frequency not in {"chapter", "verse", "section"}:
            raise ValueError("--image-frequency must be chapter or verse")
        if self.llm_backend not in {"ollama", "llamacpp"}:
            raise ValueError("--llm-backend must be ollama or llamacpp")
        if self.dpi < 150:
            raise ValueError("DPI below 150 is too low for Devanagari OCR; use 300")
        if self.image_every < 1:
            raise ValueError("--image-every must be >= 1")
        # Hard guarantee for this project: the LLM endpoint must be local.
        host = urlparse(self.llm_url).hostname
        if host not in LOCAL_HOSTS:
            raise ValueError(
                f"Refusing non-local LLM URL {self.llm_url!r}. "
                "This tool is fully local: use 127.0.0.1 / localhost only."
            )

    @property
    def book_title(self) -> str:
        if self.title:
            return self.title
        if self.input_pdf:
            return self.input_pdf.stem.replace("_", " ").replace("-", " ").strip()
        return "Telugu Book"

    def fingerprint_dict(self) -> dict:
        data = asdict(self)
        data.pop("input_pdf", None)
        data.pop("output_dir", None)
        data.pop("title", None)
        return data
