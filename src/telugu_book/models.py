from __future__ import annotations

from dataclasses import asdict, dataclass, field

UNREADABLE = "[verse text not readable in source]"


@dataclass
class WordMeaning:
    word: str
    meaning: str

    @classmethod
    def from_dict(cls, data: dict) -> "WordMeaning":
        word = next((data.get(k) for k in
                     ("word", "word_telugu", "pada", "shabda", "term")
                     if data.get(k)), "")
        meaning = next((data.get(k) for k in
                        ("meaning", "meaning_telugu", "artha", "gloss",
                         "definition") if data.get(k)), "")
        return cls(word=str(word).strip(), meaning=str(meaning).strip())


@dataclass
class Chapter:
    index: int
    title_devanagari: str
    title_telugu: str
    source_page: int | None = None
    subtitle_devanagari: str = ""
    subtitle_telugu: str = ""
    invocation_devanagari: str = ""
    invocation_telugu: str = ""
    colophon_devanagari: str = ""
    colophon_telugu: str = ""
    # Prose modes: original heading and its Telugu translation. The
    # title_devanagari/title_telugu fields mirror these for compatibility
    # with existing checkpoints, TOC code and the web UI.
    title_source: str = ""
    title_translation: str = ""
    # YouTube/time-based chapters: optional source timing/link. Older
    # checkpoints simply omit these fields.
    timestamp_start: float | None = None
    timestamp_end: float | None = None
    timestamp_label: str = ""
    source_url: str = ""

    @property
    def bookmark(self) -> str:
        return f"chap_{self.index}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Chapter":
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class Verse:
    id: str  # stable within a segmentation, e.g. v000001
    global_index: int
    chapter_index: int
    number: str  # as printed in source if found, else sequential
    devanagari: str
    telugu: str = ""
    # Prose modes (Hindi/English): original paragraph and faithful Telugu
    # translation. devanagari/telugu mirror these so checkpoints, chat and
    # human review keep working; the book body shows translation only.
    source_text: str = ""
    translation: str = ""
    source_language: str = "sanskrit"
    pratipadartha: list[WordMeaning] = field(default_factory=list)
    tatparyam: str = ""
    summary: str = ""
    bhavam: str = ""
    note: str = ""
    speaker_devanagari: str = ""
    speaker_telugu: str = ""
    image_path: str | None = None
    image_caption: str = ""
    image_prompt: str = ""
    source_page: int | None = None
    # YouTube paragraphs: timing in the source video and a deep link.
    timestamp_start: float | None = None
    timestamp_end: float | None = None
    timestamp_label: str = ""
    source_url: str = ""
    kind: str = "verse"  # verse | prose | paragraph | unreadable
    status: str = "pending"  # pending | done | failed | unreadable
    error: str = ""
    generation_fingerprint: str = ""
    quality_flags: list[str] = field(default_factory=list)
    quality_rerun_model: str = ""
    quality_rerun_fingerprint: str = ""
    correction_fingerprint: str = ""
    image_fingerprint: str = ""

    @property
    def is_unreadable(self) -> bool:
        return (self.kind == "unreadable"
                or self.devanagari.strip() == UNREADABLE
                or self.source_text.strip() == UNREADABLE)

    def to_dict(self) -> dict:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Verse":
        data = dict(data)
        data["pratipadartha"] = [
            WordMeaning.from_dict(x) if isinstance(x, dict) else x
            for x in data.get("pratipadartha", [])
        ]
        # Ignore unknown keys from older checkpoints instead of crashing.
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in allowed})
