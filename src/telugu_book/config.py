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
    subtitle: str | None = None
    source_note: str | None = None
    introduction: str | None = None
    pages: str | None = None  # e.g. "1-2" or "1-5,9"
    dpi: int = 300

    ocr: bool = True
    # Ignore a digital text layer and OCR the rendered page instead.
    # For typeset PDFs whose text layer extracts with damaged matras /
    # dropped conjunct consonants (Varuna Upapurana), where OCR of the
    # printed page can be cleaner than the embedded text.
    force_ocr: bool = False
    ocr_langs: str = "san+hin"
    ocr_correction: bool = True
    preprocess: bool = True
    split_spreads: str = "auto"  # auto | always | never

    llm_backend: str = "ollama"  # ollama | llamacpp
    llm_model: str = "qwen2.5:32b-instruct-q4_K_M"
    llm_url: str = "http://127.0.0.1:11434"
    llm_timeout: int = 900
    llm_retries: int = 3
    # Concurrent local-LLM requests for OCR correction and verse
    # generation. Ollama must also be started with a matching
    # OLLAMA_NUM_PARALLEL value; otherwise requests simply queue there.
    workers: int = 8
    # Explicit model switch inside an existing job (web "Process more
    # pages"): completed correction/verse checkpoints made with one of
    # these previous models are kept as-is, and only new or unfinished
    # work uses llm_model. Without this, changing the model would
    # fingerprint-invalidate every completed verse and redo hours of work.
    keep_completed_on_model_change: bool = False
    previous_llm_models: tuple[str, ...] = ()

    images: bool = True
    image_frequency: str = "scene"  # scene | chapter | verse (section = chapter alias)
    image_every: int = 12
    image_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    image_size: int = 1024
    image_style: str = (
        "traditional Indian miniature devotional painting, rich natural colour, "
        "fine detailed faces and hands, authentic ancient Indian clothing and setting, "
        "ornate floral border, serene sacred atmosphere, no text, no letters, no watermark"
    )

    summary_min_words: int | None = None
    quality_review: bool = True
    # Selective re-run: after generation, verses with automatic quality
    # flags (placeholder/tautology/word-list/copy/missing fields) are
    # regenerated once with this denser model, keeping whichever version
    # has fewer flags. None = flag only, no re-run. Lets a fast MoE model
    # draft a large book while dense-model time is spent only where the
    # draft looks suspicious.
    quality_model: str | None = None
    # Optional separate model for OCR/page/verse correction only.
    # Lets a model that keeps Devanagari clean correct the source while
    # a faster/more fluent Telugu model generates meanings.
    correction_model: str | None = None
    think: bool = False
    # Multimodal local model used to transcribe page images instead of
    # Tesseract (vision OCR). None = Tesseract.
    vision_model: str | None = None
    # Different local model for draft-review-revise cross-check.
    review_model: str | None = None
    show_devanagari: bool = True
    telugu_font: str = "Noto Serif Telugu"
    devanagari_font: str = "Noto Serif Devanagari"

    resume: bool = True
    retry_failed: bool = False
    ocr_only: bool = False
    max_verses: int | None = None

    def validate(self) -> None:
        if self.split_spreads not in {"auto", "always", "never"}:
            raise ValueError("--split-spreads must be auto, always or never")
        if self.image_frequency not in {"scene", "chapter", "verse", "section"}:
            raise ValueError("--image-frequency must be scene, chapter or verse")
        if self.llm_backend not in {"ollama", "llamacpp"}:
            raise ValueError("--llm-backend must be ollama or llamacpp")
        if self.dpi < 150:
            raise ValueError("DPI below 150 is too low for Devanagari OCR; use 300")
        if self.image_every < 1:
            raise ValueError("--image-every must be >= 1")
        if not 1 <= self.workers <= 64:
            raise ValueError("--workers must be between 1 and 64")
        # Hard guarantee for this project: the LLM endpoint must be local.
        host = urlparse(self.llm_url).hostname
        if host not in LOCAL_HOSTS:
            raise ValueError(
                f"Refusing non-local LLM URL {self.llm_url!r}. "
                "This tool is fully local: use 127.0.0.1 / localhost only."
            )

    @property
    def effective_workers(self) -> int:
        """Safe concurrency for real-book prompts.

        Synthetic short-prompt benchmarks favoured 64 workers, but real
        correction/generation prompts made Ollama return HTTP 500 across
        workers at both 64 and 16, for MoE and dense models alike. Cap
        effective concurrency at 8 until a realistic verse-task benchmark
        on the target Mac proves a higher setting stable. The requested
        value is retained so existing jobs/logs remain understandable.
        """
        return min(self.workers, 8)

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
