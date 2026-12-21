from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from urllib.parse import urlparse

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

SOURCE_LANGUAGES = ("sanskrit", "telugu", "hindi", "english")
# "auto" is for website/YouTube sources. Website: Telugu-script page ->
# Telugu verse mode, Devanagari page -> Hindi prose, otherwise English.
# YouTube: the spoken language is detected from captions/transcription
# and every language is handled as prose paragraphs.
SOURCE_LANGUAGE_CHOICES = SOURCE_LANGUAGES + ("auto",)
# Backward-compatible alias: the original tool was described as
# Sanskrit/Hindi, but its verse/pratipadartha mode is the Sanskrit mode.
SOURCE_LANGUAGE_ALIASES = {"sanskrit-hindi": "sanskrit"}
DEFAULT_OCR_LANGS = {
    "sanskrit": "san+hin",
    "telugu": "tel",
    "hindi": "hin",
    "english": "eng",
}

# Scanned PDF -> Text PDF page: OCR language choices (label -> the
# Tesseract language pack string).  Telugu is the default.
SCANNED_SOURCE_KINDS = ("printed", "handwritten", "mixed")
SCANNED_OCR_LANGUAGES = {
    "auto": "tel+hin+eng",
    "telugu": "tel",
    "english": "eng",
    "hindi": "hin",
    "sanskrit": "san+hin",
    "telugu-english": "tel+eng",
}
# Selectable scanned-conversion outputs.  "typed_pdf" (fresh typed
# clean pages) is the primary download; "searchable" (original
# scanned look, smaller) is always generated as secondary.  Plain-text PDF is deliberately NOT a default: it
# reflows the text and loses the original look.
SCANNED_OUTPUTS = ("searchable", "typed_pdf", "txt", "docx", "epub", "plain_pdf",
                   "page_images", "markdown", "html", "audio",
                   "chapters")
DEFAULT_SCANNED_OUTPUTS = ("searchable", "typed_pdf", "txt")


def normalize_scanned_outputs(value) -> tuple[str, ...]:
    """Normalise scanned output selection (list/tuple/comma string).

    Searchable PDF is always included first; unknown names raise.
    """
    if value is None:
        items = list(DEFAULT_SCANNED_OUTPUTS)
    elif isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",")
                 if part.strip()]
    else:
        items = [str(part).strip().lower() for part in value
                 if str(part).strip()]
    unknown = [item for item in items if item not in SCANNED_OUTPUTS]
    if unknown:
        raise ValueError(
            "Scanned outputs must be chosen from: "
            + ", ".join(SCANNED_OUTPUTS))
    chosen = {"searchable", *items}
    return tuple(name for name in SCANNED_OUTPUTS if name in chosen)

# Image presets shown in the Web UI.  The model id is stored in the
# existing image_model job option; a custom Hugging Face/local model id
# can still be entered in the UI.  Download sizes are first-use,
# approximate, and deliberately shown in the labels so a large model is
# never selected by surprise.
DEFAULT_IMAGE_MODEL = "Tongyi-MAI/Z-Image-Turbo"
IMAGE_MODEL_PRESETS = (
    {
        "id": "Tongyi-MAI/Z-Image-Turbo",
        "label": "High quality (recommended) — Z-Image-Turbo · ~33 GB first download · 9 steps",
    },
    {
        "id": "black-forest-labs/FLUX.2-klein-4B",
        "label": "Fast quality — FLUX.2-klein-4B · ~24 GB first download · 4 steps",
    },
    {
        "id": "Qwen/Qwen-Image-2512",
        "label": "Best detail, very slow — Qwen-Image-2512 · ~58 GB first download · 50 steps · slow on Mac/MPS",
    },
    {
        "id": "stabilityai/stable-diffusion-xl-base-1.0",
        "label": "Balanced/current — SDXL base · smaller download · 40 steps",
    },
)
DEFAULT_IMAGE_STYLE = (
    "authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, "
    "sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography "
    "for the named deity including correct attributes, vahana, weapons and clothing, "
    "rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread "
    "and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, "
    "conch and kamandalu only when scene-appropriate, rich natural colour, fine "
    "detailed faces and hands, ornate floral border, no text, no letters, no watermark"
)
LEGACY_IMAGE_STYLE = (
    "traditional Indian miniature devotional painting, rich natural colour, "
    "fine detailed faces and hands, authentic ancient Indian clothing and setting, "
    "ornate floral border, serene sacred atmosphere, no text, no letters, no watermark"
)
# Used only when a Hindi/English prose book still carries the untouched
# Hindu default style: preserve that source's own tradition instead of
# forcing Hindu elements onto a book that may not be Hindu scripture.
SOURCE_FAITHFUL_IMAGE_STYLE = (
    "traditional detailed book illustration faithful to the source's own period, "
    "culture and tradition, rich natural colour, fine detailed faces and hands, "
    "period-accurate clothing and setting, ornate floral border, serene atmosphere, "
    "no text, no letters, no watermark"
)


def normalize_source_language(value: str | None) -> str:
    language = (value or "sanskrit").strip().lower()
    language = SOURCE_LANGUAGE_ALIASES.get(language, language)
    if language not in SOURCE_LANGUAGE_CHOICES:
        raise ValueError(
            "--source-language must be sanskrit, telugu, hindi, english "
            "or auto (website/YouTube only; sanskrit-hindi is an alias "
            "for sanskrit)")
    return language


@dataclass
class Config:
    """All runtime options. Defaults target an M2 Max / 64 GB Mac."""

    input_pdf: Path | None = None
    # Website source: extracted readable blocks JSON (see website.py)
    # plus the page URL for the source note/report. Mutually exclusive
    # with input_pdf in practice; website wins when both are set.
    input_website: Path | None = None
    website_url: str | None = None
    website_crawl: bool = False  # crawl same-site chapter links into one book
    website_max_chapters: int = 60
    # YouTube source: a single video or playlist URL. Audio is fetched
    # with yt-dlp and transcribed locally by default; captions are an
    # explicit Advanced fast-path option only.
    youtube_url: str | None = None
    youtube_use_captions: bool = False
    youtube_transcription_engine: str = "auto"  # auto|mlx-whisper|faster-whisper|openai-whisper
    youtube_transcription_model: str = "large-v3"
    youtube_show_timestamps: bool = False
    youtube_cleanup_transcript: bool = True
    youtube_max_videos: int = 20
    youtube_section_minutes: int = 10
    youtube_sample_minutes: int = 10
    sample_mode: bool = False
    # Why these sample pages were chosen (auto body sample from
    # Archive OCR / text layer / heuristic, or explicit Pages).
    # Logged in Job options; never a silent pages 1-5.
    sample_reason: str = ""
    include_glossary: bool = True  # pratipadartha glossary appendix
    output_dir: Path = Path("output")
    output_name: str = "telugu-book"
    title: str | None = None
    subtitle: str | None = None
    source_note: str | None = None
    introduction: str | None = None
    pages: str | None = None  # e.g. "1-2" or "1-5,9"
    dpi: int = 300
    # sanskrit = Devanagari verse mode (pratipadartha/tatparyam/vivaranam);
    # telugu = Telugu-script Sanskrit verse mode with the same fields;
    # hindi/english = prose paragraph translation to Telugu.
    source_language: str = "sanskrit"
    # book = the modes above. telugu-text = plain conversion of a
    # scanned Telugu PDF to one searchable same-look PDF + TXT (tel OCR
    # only; no translation, pratipadartha, introduction or images).
    # Distinct from source_language="telugu" verse mode.
    conversion_mode: str = "book"  # book | telugu-text
    # Searchable (same-look) PDF image quality for telugu-text mode:
    # balanced (default, aims smaller than source) | smaller | best.
    scanned_pdf_quality: str = "balanced"
    # OCR language for the scanned conversion page (see
    # SCANNED_OCR_LANGUAGES); drives ocr_langs in telugu-text mode.
    scanned_ocr_language: str = "telugu"
    # printed (default, unchanged) | handwritten notes | mixed
    # printed+handwritten.  Drives OCR engine weights/prompts and
    # the OCR checkpoint fingerprint.
    scanned_source_kind: str = "printed"
    # Outputs to generate for a scanned conversion; searchable is
    # always included (see normalize_scanned_outputs).
    scanned_outputs: tuple[str, ...] = DEFAULT_SCANNED_OUTPUTS
    # Optional scanned-conversion enhancements (all off/default-safe;
    # the simple searchable PDF + TXT flow is unchanged).
    scanned_remove_blank: bool = False
    scanned_remove_duplicates: bool = False
    scanned_crop_margins: bool = False
    scanned_deskew: bool = True
    scanned_cleanup: str = "none"  # none | enhance | bw
    scanned_remove_header_footer: bool = False
    scanned_spellcheck: bool = False
    scanned_preserve_tables: bool = False
    scanned_rename_by_title: bool = False
    scanned_bookmarks: bool = True
    # Sample-first OCR quality gate for scanned conversions: OCR a
    # 5-page sample with several variants (language/PSM/preprocessing/
    # DPI), score garbage, apply the best, and stop a long run whose
    # sample is garbage unless correction/vision is on or the user
    # explicitly allows it.  .16 typed 481 pages of raw garbage with
    # no warning; this gate exists so that cannot happen silently.
    scanned_sample_gate: bool = True
    scanned_allow_garbage: bool = False
    scanned_sample_approved: bool = False
    # Tesseract page-segmentation mode for scanned conversion.
    # Measured on Sarat's old Telugu print: raw PSM 3/4 beat the old
    # preprocessed PSM 6; the sample gate can still override per book.
    scanned_ocr_psm: int = 3

    ocr: bool = True
    # Ignore a digital text layer and OCR the rendered page instead.
    # For typeset PDFs whose text layer extracts with damaged matras /
    # dropped conjunct consonants (Varuna Upapurana), where OCR of the
    # printed page can be cleaner than the embedded text.
    force_ocr: bool = False
    # None = default for the source language (san+hin / hin / eng).
    # An explicit value is always respected.
    ocr_langs: str | None = None
    ocr_correction: bool = True
    # Archive.org full OCR text (djvu.txt) cross-check for Archive
    # sources: auto = use per page only when clearly cleaner than
    # local OCR; prefer = use when usable; off = local OCR only.
    # Fetching the source text is allowed; translation stays local.
    archive_ocr_mode: str = "auto"  # auto | prefer | off
    archive_text_url: str | None = None
    archive_identifier: str | None = None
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
    image_model: str = DEFAULT_IMAGE_MODEL
    image_size: int = 1024
    image_style: str = DEFAULT_IMAGE_STYLE

    summary_min_words: int | None = None
    # Verse generation: "single" = one LLM call returns pratipadartha +
    # tatparyam + vivaranam + bhavam + note as JSON (validated with the
    # same gates, one retry, then multi-call fallback); "multi" = the
    # older one-call-per-field path. Single is the default: at dense-32B
    # speed the five calls/verse (incl. review) dominated book time.
    generation_mode: str = "single"  # single | multi
    # Quality review: "flagged" (default) reviews only verses with
    # mechanical quality flags; "full" reviews every verse/paragraph;
    # "none" disables review. quality_review is kept in sync for
    # backward compatibility (False == review_mode "none").
    review_mode: str = "flagged"  # flagged | full | none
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
    surya_ocr: bool = False
    # Different local model for draft-review-revise cross-check.
    review_model: str | None = None
    show_devanagari: bool = True
    telugu_font: str = "Noto Serif Telugu"
    devanagari_font: str = "Noto Serif Devanagari"

    resume: bool = True
    retry_failed: bool = False
    ocr_only: bool = False
    max_verses: int | None = None
    # Internal one-shot actions set by the Web UI "Regenerate images"
    # button.  They are not stored as ordinary job options: images_only
    # loads OCR/correction/segmentation/verse checkpoints and rebuilds
    # the book without regenerating text; force_regenerate_images
    # regenerates cover/scene prompts and images even when fingerprints
    # match; regenerate_image_target is "cover" or one verse id.
    images_only: bool = False
    force_regenerate_images: bool = False
    regenerate_image_target: str | None = None
    # Internal one-shot action set by the Web UI "Regenerate bhavam"
    # button: loads processed checkpoints, regenerates only the detailed
    # bhavam (all verses, or regenerate_bhavam_target verse id), reuses
    # OCR/correction/segmentation/other fields/images, rebuilds book.
    bhavam_only: bool = False
    regenerate_bhavam_target: str | None = None
    # Cooperative stop between units (processing, YouTube fetch/
    # transcription chunks, image/bhavam regeneration).
    cancel_event: object | None = field(default=None, repr=False, compare=False)
    # Telemetry DB identity (Web UI sets these; CLI runs derive them).
    # telemetry_db_path is web-data/telemetry.db so token history
    # survives code updates that preserve web-data.  None = derive
    # from output_dir (web layout) or ./web-data (CLI).
    telemetry_db_path: Path | None = None
    job_id: str = ""
    job_title: str = ""
    source_type: str = ""
    operation: str = "process"
    processing_preset: str = ""

    def __post_init__(self) -> None:
        self.conversion_mode = (self.conversion_mode or "book").strip().lower()
        if self.conversion_mode == "telugu-text":
            # Plain scanned OCR conversion: never verse/translation.
            self.source_language = "telugu"
            self.images = False
            self.include_glossary = False
            self.scanned_ocr_language = (
                self.scanned_ocr_language or "telugu").strip().lower()
            if self.scanned_ocr_language in SCANNED_OCR_LANGUAGES:
                self.ocr_langs = SCANNED_OCR_LANGUAGES[
                    self.scanned_ocr_language]
            try:
                self.scanned_outputs = normalize_scanned_outputs(
                    self.scanned_outputs)
            except ValueError:
                pass  # validate() reports it with a clear message
        self.generation_mode = (self.generation_mode or "single").strip().lower()
        self.review_mode = (self.review_mode or "flagged").strip().lower()
        if not self.quality_review:
            self.review_mode = "none"
        self.quality_review = self.review_mode != "none"
        self.source_language = normalize_source_language(self.source_language)
        if not self.ocr_langs:
            self.ocr_langs = DEFAULT_OCR_LANGS.get(
                self.source_language, "san+hin")

    @property
    def is_website(self) -> bool:
        return bool(self.input_website or self.website_url)

    @property
    def is_youtube(self) -> bool:
        return bool(self.youtube_url)

    @property
    def is_prose(self) -> bool:
        """Paragraph-wise Telugu translation/cleanup.

        Hindi/English books are prose. A YouTube transcript is prose in
        every spoken language (including Sanskrit and Telugu), never
        pratipadartha verse mode.
        """
        return (self.is_youtube or self.is_telugu_text
                or self.source_language in {"hindi", "english"})

    @property
    def is_telugu_text(self) -> bool:
        """Plain scanned-Telugu-PDF -> text-PDF conversion mode."""
        return (getattr(self, "conversion_mode", "book") or "book") \
            .strip().lower() == "telugu-text"

    @property
    def is_telugu(self) -> bool:
        """Telugu-script Sanskrit verse mode (not Telugu YouTube prose,
        and not plain Telugu scanned-text conversion)."""
        return (self.source_language == "telugu" and not self.is_youtube
                and not self.is_telugu_text)

    @property
    def effective_image_style(self) -> str:
        """Style actually sent to the image model.

        Sanskrit/Telugu scripture uses the Hindu-authentic default.  If a
        Hindi/English prose job still has that untouched default, use a
        source-faithful style instead of forcing Hindu elements onto a
        book whose own tradition may be different.  A style the user
        edited is always respected.
        """
        if ((self.is_youtube
             or self.source_language in {"hindi", "english"})
                and self.image_style.strip() == DEFAULT_IMAGE_STYLE):
            return SOURCE_FAITHFUL_IMAGE_STYLE
        return self.image_style

    def validate(self) -> None:
        self.conversion_mode = (self.conversion_mode or "book").strip().lower()
        if self.conversion_mode not in {"book", "telugu-text"}:
            raise ValueError(
                "Conversion mode must be book or telugu-text")
        self.scanned_pdf_quality = (
            self.scanned_pdf_quality or "balanced").strip().lower()
        if self.scanned_pdf_quality not in {"balanced", "smaller", "best"}:
            raise ValueError(
                "Scanned PDF quality must be balanced, smaller or best")
        self.scanned_ocr_language = (
            self.scanned_ocr_language or "telugu").strip().lower()
        if self.scanned_ocr_language not in SCANNED_OCR_LANGUAGES:
            raise ValueError(
                "Scanned OCR language must be one of: "
                + ", ".join(SCANNED_OCR_LANGUAGES))
        self.scanned_source_kind = (
            self.scanned_source_kind or "printed").strip().lower()
        if self.scanned_source_kind not in SCANNED_SOURCE_KINDS:
            raise ValueError(
                "Scanned source kind must be printed, handwritten or mixed")
        self.scanned_outputs = normalize_scanned_outputs(
            self.scanned_outputs)
        self.scanned_cleanup = (
            self.scanned_cleanup or "none").strip().lower()
        if self.scanned_cleanup not in {"none", "enhance", "bw"}:
            raise ValueError(
                "Scanned cleanup must be none, enhance or bw")
        if self.is_telugu_text:
            if self.is_website or self.is_youtube:
                raise ValueError(
                    "Telugu scanned PDF -> Text PDF needs a PDF file "
                    "or PDF link, not a webpage/YouTube source")
            self.source_language = "telugu"
            self.images = False
            self.include_glossary = False
            self.ocr_langs = SCANNED_OCR_LANGUAGES[
                self.scanned_ocr_language]
        # Re-normalize in case a caller mutated the field after creation.
        self.generation_mode = (self.generation_mode or "single").strip().lower()
        self.review_mode = (self.review_mode or "flagged").strip().lower()
        if not self.quality_review:
            self.review_mode = "none"
        self.quality_review = self.review_mode != "none"
        self.source_language = normalize_source_language(self.source_language)
        if not self.ocr_langs:
            self.ocr_langs = DEFAULT_OCR_LANGS.get(
                self.source_language, "san+hin")
        if self.source_language == "auto" and not (
                self.is_website or self.is_youtube):
            raise ValueError(
                "Source language Auto is for Website/YouTube URL sources; "
                "choose Sanskrit, Telugu, Hindi or English for a PDF")
        self.youtube_transcription_engine = (
            self.youtube_transcription_engine or "auto").strip().lower()
        self.youtube_transcription_model = (
            self.youtube_transcription_model or "large-v3").strip().lower()
        if self.youtube_transcription_engine not in {
                "auto", "mlx-whisper", "faster-whisper", "openai-whisper"}:
            raise ValueError(
                "YouTube transcription engine must be auto, mlx-whisper, "
                "faster-whisper or openai-whisper")
        if self.youtube_transcription_model not in {
                "tiny", "base", "small", "medium", "large-v3-turbo",
                "large-v3"}:
            raise ValueError(
                "YouTube transcription model must be tiny, base, small, "
                "medium, large-v3-turbo or large-v3")
        if not 1 <= self.youtube_max_videos <= 100:
            raise ValueError("YouTube playlist maximum videos must be 1-100")
        if not 1 <= self.youtube_section_minutes <= 120:
            raise ValueError("YouTube section minutes must be 1-120")
        if not 1 <= self.youtube_sample_minutes <= 180:
            raise ValueError("YouTube sample minutes must be 1-180")
        if self.generation_mode not in {"single", "multi"}:
            raise ValueError("--generation-mode must be single or multi")
        if self.review_mode not in {"flagged", "full", "none"}:
            raise ValueError("--review-mode must be flagged, full or none")
        self.archive_ocr_mode = (self.archive_ocr_mode or "auto").strip().lower()
        if self.archive_ocr_mode not in {"auto", "prefer", "off"}:
            raise ValueError("Archive OCR must be auto, prefer or off")
        if self.archive_text_url and not str(self.archive_text_url).startswith(
                ("https://archive.org/download/",
                 "https://www.archive.org/download/")):
            raise ValueError("Archive OCR text URL must be an archive.org download URL")
        if self.split_spreads not in {"auto", "always", "never"}:
            raise ValueError("--split-spreads must be auto, always or never")
        if self.image_frequency not in {"scene", "chapter", "verse", "section"}:
            raise ValueError("--image-frequency must be scene, chapter or verse")
        if self.llm_backend not in {"ollama", "llamacpp"}:
            raise ValueError("--llm-backend must be ollama or llamacpp")
        if self.scanned_ocr_psm not in {3, 4, 6}:
            raise ValueError("Scanned OCR PSM must be 3, 4 or 6")
        if not 150 <= self.dpi <= 600:
            raise ValueError("DPI must be between 150 and 600; use 300")
        if not 1 <= self.image_every <= 100:
            raise ValueError("--image-every must be between 1 and 100")
        if not 256 <= self.image_size <= 2048:
            raise ValueError("--image-size must be between 256 and 2048")
        if not 1 <= self.website_max_chapters <= 500:
            raise ValueError("Website max chapters must be between 1 and 500")
        if not 1 <= self.workers <= 64:
            raise ValueError("--workers must be between 1 and 64")
        if self.summary_min_words is not None and not (
                1 <= self.summary_min_words <= 10000):
            raise ValueError("--summary-min-words must be between 1 and 10000")
        if self.max_verses is not None and not 1 <= self.max_verses <= 100000:
            raise ValueError("--max-verses must be between 1 and 100000")
        if not 10 <= self.llm_timeout <= 7200:
            raise ValueError("LLM timeout must be between 10 and 7200 seconds")
        if not 0 <= self.llm_retries <= 10:
            raise ValueError("LLM retries must be between 0 and 10")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}",
                            self.output_name or "") or ".." in self.output_name:
            raise ValueError(
                "Output name must use only letters, numbers, dot, dash or "
                "underscore, with no path separators")
        if self.ocr_langs and not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_]*(\+[A-Za-z][A-Za-z0-9_]*)*",
                self.ocr_langs):
            raise ValueError(
                "OCR languages must look like san+hin, hin or eng")
        for label, model in (
                ("Model", self.llm_model),
                ("Quality model", self.quality_model),
                ("Correction model", self.correction_model),
                ("Vision model", self.vision_model),
                ("Review model", self.review_model)):
            if model is not None and (
                    not str(model).strip() or len(str(model)) > 200
                    or any(ch.isspace() for ch in str(model))):
                raise ValueError(f"{label} name is invalid")
        if self.images and (not self.image_model.strip()
                            or not self.image_style.strip()):
            raise ValueError("Image model and image style cannot be blank")
        if self.regenerate_image_target is not None and not re.fullmatch(
                r"cover|[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
                self.regenerate_image_target):
            raise ValueError("Image regeneration target is invalid")
        # Hard guarantee for this project: the LLM endpoint must be local.
        parsed_url = urlparse(self.llm_url)
        host = parsed_url.hostname
        if parsed_url.scheme not in {"http", "https"} or host not in LOCAL_HOSTS:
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
        if self.input_pdf and not self.is_website and not self.is_youtube:
            return self.input_pdf.stem.replace("_", " ").replace("-", " ").strip()
        if self.is_youtube:
            return "YouTube Telugu Book"
        if self.website_url:
            from urllib.parse import urlparse as _parse
            return _parse(self.website_url).hostname or "Website"
        return "Telugu Book"

    def fingerprint_dict(self) -> dict:
        data = asdict(self)
        data.pop("input_pdf", None)
        data.pop("input_website", None)
        data.pop("youtube_url", None)
        data.pop("output_dir", None)
        data.pop("title", None)
        data.pop("images_only", None)
        data.pop("force_regenerate_images", None)
        data.pop("regenerate_image_target", None)
        data.pop("cancel_event", None)
        # Telemetry identity must never invalidate checkpoints.
        for key in ("telemetry_db_path", "job_id", "job_title",
                    "source_type", "operation", "processing_preset"):
            data.pop(key, None)
        return data
