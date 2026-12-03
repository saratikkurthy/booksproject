"""Per-verse language work with validation and re-ask on malformed output.

Each field is generated independently so the pipeline can checkpoint after
pratipadartha, again after tatparyam, and again after the summary.
"""
from __future__ import annotations

import re
from typing import Callable

from . import prompts
from .llm import parse_json_response
from .models import UNREADABLE, Verse, WordMeaning
from .transliteration import contains_telugu, devanagari_to_telugu, word_count


class GenerationError(RuntimeError):
    pass


def _devanagari_count(text: str) -> int:
    return len(re.findall(r"[\u0900-\u097f]", text or ""))


def correct_ocr_page(llm, raw_text: str, max_chars: int = 6000) -> str:
    """Correct one page, chunking long pages at paragraph boundaries.

    Guardrail: if the model deletes most Devanagari or replaces it with
    unreadable markers, keep the raw OCR instead. Raw imperfect text is
    far more useful than a page of markers.
    """
    if len(raw_text) <= max_chars:
        system, prompt = prompts.ocr_correction(raw_text)
        corrected = llm.generate(system, prompt, temperature=0.1, max_tokens=3000)
        raw_dev = _devanagari_count(raw_text)
        corrected_dev = _devanagari_count(corrected)
        if raw_dev >= 100 and corrected_dev < raw_dev * 0.55:
            return raw_text
        if corrected.count(UNREADABLE) > max(2, raw_text.count(UNREADABLE) + 2):
            return raw_text
        return corrected
    chunks, current = [], ""
    for para in raw_text.split("\n"):
        if len(current) + len(para) + 1 > max_chars and current:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current:
        chunks.append(current)
    return "\n".join(correct_ocr_page(llm, c, max_chars) for c in chunks)


def pratipadartha_text(verse: Verse) -> str:
    return "; ".join(f"{w.word} — {w.meaning}" for w in verse.pratipadartha)


def _pratipadartha_chunks(text: str, max_chars: int = 220) -> list[str]:
    chunks: list[str] = []
    current = ""
    for token in re.split(r"(\s+)", text.strip()):
        if not token:
            continue
        if current and len(current) + len(token) > max_chars and token.strip():
            chunks.append(current.strip())
            current = token
        else:
            current += token
    if current.strip():
        chunks.append(current.strip())
    return chunks or [text]


def ensure_pratipadartha(
    llm,
    verse: Verse,
    attempts: int = 3,
    progress: Callable[[str], None] | None = None,
) -> None:
    if verse.pratipadartha:
        return
    chunks = _pratipadartha_chunks(verse.devanagari)
    all_words: list[WordMeaning] = []
    for index, chunk in enumerate(chunks, 1):
        if progress and len(chunks) > 1:
            progress(f"pratipadartha chunk {index}/{len(chunks)}")
        last: Exception | None = None
        for _ in range(attempts):
            try:
                system, prompt = prompts.pratipadartha(
                    chunk, devanagari_to_telugu(chunk))
                data = parse_json_response(llm.generate(
                    system, prompt, json_mode=True, max_tokens=1000))
                items = data.get("words") if isinstance(data, dict) else data
                if not isinstance(items, list) or not items:
                    raise ValueError("pratipadartha JSON has no words list")
                words = [WordMeaning.from_dict(x) for x in items
                         if isinstance(x, dict)]
                words = [w for w in words if w.word and w.meaning]
                if not words:
                    raise ValueError("pratipadartha words are empty")
                if not any(contains_telugu(w.meaning) for w in words):
                    raise ValueError("pratipadartha meanings are not in Telugu")
                all_words.extend(words)
                break
            except Exception as exc:  # malformed local-model output: re-ask
                last = exc
        else:
            raise GenerationError(
                f"pratipadartha chunk {index}/{len(chunks)} failed after "
                f"{attempts} tries: {last}")
    verse.pratipadartha = all_words


def ensure_tatparyam(llm, verse: Verse, attempts: int = 3) -> None:
    if verse.tatparyam:
        return
    last: Exception | None = None
    for _ in range(attempts):
        try:
            system, prompt = prompts.tatparyam(
                verse.devanagari, verse.telugu, pratipadartha_text(verse)
            )
            text = llm.generate(system, prompt, max_tokens=600).strip()
            if not contains_telugu(text) or word_count(text) < 3:
                raise ValueError("tatparyam is not usable Telugu prose")
            verse.tatparyam = text
            return
        except Exception as exc:
            last = exc
    raise GenerationError(f"tatparyam failed after {attempts} tries: {last}")


def summary_target_words(verse: Verse, summary_min_words: int | None) -> int:
    tatparyam_words = word_count(verse.tatparyam)
    return max(summary_min_words or 0, tatparyam_words + 30, int(tatparyam_words * 1.5) + 1)


def ensure_summary(
    llm,
    verse: Verse,
    summary_min_words: int | None = None,
    attempts: int = 4,
) -> None:
    """Summary must be longer (more words) than the tatparyam -- checked."""
    tatparyam_words = word_count(verse.tatparyam)
    if verse.summary and word_count(verse.summary) > tatparyam_words:
        return
    target = summary_target_words(verse, summary_min_words)
    previous = verse.summary
    last: Exception | None = None
    for _ in range(attempts):
        try:
            system, prompt = prompts.summary(
                verse.telugu, verse.tatparyam, target, previous_attempt=previous
            )
            text = llm.generate(system, prompt, temperature=0.4, max_tokens=900).strip()
            if not contains_telugu(text):
                raise ValueError("summary is not in Telugu")
            if word_count(text) <= tatparyam_words:
                previous = text
                raise ValueError(
                    f"summary {word_count(text)} words <= tatparyam {tatparyam_words} words"
                )
            verse.summary = text
            return
        except Exception as exc:
            last = exc
    raise GenerationError(f"summary failed after {attempts} tries: {last}")


def generate_verse(
    llm,
    verse: Verse,
    summary_min_words: int | None = None,
    checkpoint: Callable[[Verse], None] | None = None,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Fill missing fields, checkpointing after each completed field."""
    if progress:
        progress("pratipadartha")
    ensure_pratipadartha(llm, verse, progress=progress)
    if checkpoint:
        checkpoint(verse)
    if progress:
        progress("tatparyam")
    ensure_tatparyam(llm, verse)
    if checkpoint:
        checkpoint(verse)
    if progress:
        progress("vivaranam")
    ensure_summary(llm, verse, summary_min_words=summary_min_words)
    if checkpoint:
        checkpoint(verse)
    verse.status = "done"
    verse.error = ""
    if checkpoint:
        checkpoint(verse)
