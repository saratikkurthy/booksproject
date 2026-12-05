"""Per-verse language work with validation and re-ask on malformed output.

Each field is generated independently so the pipeline can checkpoint after
pratipadartha, again after tatparyam, and again after the summary.

Muse-style notes (prompt version 5): OCR correction asks only for changed
lines, pratipadartha uses compact JSON pairs, prompts avoid repeating a
verse in two scripts, one uniform context size is used for every call,
and vivaranam targets ~18% longer than tatparyam before the prompt aim.
All required stages/fields remain. Pratipadartha chunks are kept small
and a chunk whose reply hits the token cap is split and redone, so a
truncated reply cannot silently drop the tail words of a chunk.
"""
from __future__ import annotations

import json
import math
import re
from typing import Callable

from . import prompts
from .llm import LLMUnavailableError, generate_local, parse_json_response
from .models import UNREADABLE, Verse, WordMeaning
from .transliteration import contains_telugu, word_count


class GenerationError(RuntimeError):
    pass


def _devanagari_count(text: str) -> int:
    return len(re.findall(r"[\u0900-\u097f]", text or ""))


def _correction_guardrail(raw_text: str, corrected: str) -> str:
    """Keep raw OCR if correction deletes text or invents unreadable gaps."""
    raw_dev = _devanagari_count(raw_text)
    corrected_dev = _devanagari_count(corrected)
    if raw_dev >= 100 and corrected_dev < raw_dev * 0.55:
        return raw_text
    if corrected.count(UNREADABLE) > max(2, raw_text.count(UNREADABLE) + 2):
        return raw_text
    raw_lines = [line for line in raw_text.splitlines() if line.strip()]
    corrected_lines = [line for line in corrected.splitlines() if line.strip()]
    if len(raw_lines) >= 8 and len(corrected_lines) < len(raw_lines) * 0.6:
        return raw_text  # correction collapsed the page into long lines
    raw_numbers = len(re.findall(r"(?<!\S)[०-९0-9]{1,3}(?!\S)", raw_text))
    corrected_numbers = len(re.findall(
        r"(?<!\S)[०-९0-9]{1,3}(?!\S)", corrected))
    if raw_numbers >= 6 and corrected_numbers < raw_numbers * 0.5:
        return raw_text  # verse numbers were lost; segmentation would merge
    return corrected


def _apply_correction_edits(raw_text: str, data) -> str:
    """Apply validated [line_number, corrected_line] edits to raw OCR."""
    if not isinstance(data, dict) or not isinstance(data.get("edits"), list):
        raise ValueError("OCR correction JSON has no edits list")
    lines = raw_text.split("\n")
    seen: set[int] = set()
    for edit in data["edits"]:
        if not isinstance(edit, list) or len(edit) != 2:
            raise ValueError(f"invalid OCR edit: {edit!r}")
        line_no, corrected = edit
        if not isinstance(line_no, int) or isinstance(line_no, bool):
            raise ValueError(f"invalid OCR edit line number: {line_no!r}")
        if line_no < 1 or line_no > len(lines) or line_no in seen:
            raise ValueError(f"OCR edit line out of range/duplicate: {line_no}")
        if not isinstance(corrected, str) or "\n" in corrected:
            raise ValueError(f"invalid corrected OCR line: {corrected!r}")
        original = lines[line_no - 1]
        if original.strip() and not corrected.strip():
            raise ValueError("OCR edit deletes a non-empty line")
        # A corrected line should be recognisably the same line, not a
        # hallucinated expansion.
        if len(corrected) > max(len(original) * 3 + 50, len(original) + 200):
            raise ValueError("OCR edit expands a line implausibly")
        seen.add(line_no)
        lines[line_no - 1] = corrected
    return "\n".join(lines)


def correct_ocr_page(llm, raw_text: str, max_chars: int = 6000,
                     log: Callable[[str], None] | None = None) -> str:
    """Correct one page, chunking long pages at paragraph boundaries.

    The model returns only changed lines; unchanged lines are copied
    locally instead of being regenerated token by token. If the edit JSON
    is unusable, fall back once to full-page correction. Guardrail: if the
    model deletes most Devanagari or replaces it with unreadable markers,
    keep the raw OCR instead.
    """
    if len(raw_text) <= max_chars:
        if len(raw_text) > 3000:
            # Dense pages: the model tends to edit nearly every line, hit
            # the edit-token cap, and leave later lines uncorrected. One
            # full-page correction is more predictable for these pages.
            if log:
                log("  dense page: using full-page OCR correction")
            system, prompt = prompts.ocr_correction(raw_text)
            corrected = generate_local(
                llm, system, prompt,
                temperature=0.1,
                max_tokens=3000,
                context_tokens=8192,
            )
            return _correction_guardrail(raw_text, corrected)
        numbered = "\n".join(
            f"{index}|{line}"
            for index, line in enumerate(raw_text.split("\n"), 1)
        )
        system, prompt = prompts.ocr_correction_edits(numbered)
        try:
            response = generate_local(
                llm, system, prompt,
                json_mode=True,
                temperature=0.1,
                # Changed lines only: normally far below a full-page rewrite.
                max_tokens=min(1800, max(500, len(raw_text))),
                context_tokens=8192,
            )
            corrected = _apply_correction_edits(
                raw_text, parse_json_response(response))
            return _correction_guardrail(raw_text, corrected)
        except LLMUnavailableError:
            # Ollama infrastructure failure is not malformed content:
            # do not make another doomed fallback call.
            raise
        except Exception as exc:
            # One full-page fallback preserves the correction stage when a
            # model cannot follow the compact edit format.
            if log:
                log(f"  OCR line-edit correction unusable ({exc}); "
                    "falling back to full-page correction")
            system, prompt = prompts.ocr_correction(raw_text)
            corrected = generate_local(
                llm, system, prompt,
                temperature=0.1,
                max_tokens=3000,
                context_tokens=8192,
            )
            return _correction_guardrail(raw_text, corrected)
    chunks, current = [], ""
    for para in raw_text.split("\n"):
        if len(current) + len(para) + 1 > max_chars and current:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current:
        chunks.append(current)
    return "\n".join(correct_ocr_page(llm, c, max_chars, log=log)
                     for c in chunks)


def correct_verse_text(llm, text: str, context: str = "") -> str:
    """Verse-level OCR correction, proofread twice, strict guardrails."""
    current = text
    for _ in range(2):
        system, prompt = prompts.verse_correction(current, context)
        corrected = generate_local(
            llm, system, prompt, temperature=0.0,
            max_tokens=min(900, max(200, len(text) * 2)),
            context_tokens=8192,
        ).strip()
        raw_lines = [line for line in text.splitlines() if line.strip()]
        corrected_lines = [line for line in corrected.splitlines()
                           if line.strip()]
        if (len(corrected_lines) != len(raw_lines)
                or _devanagari_count(corrected)
                < _devanagari_count(text) * 0.8
                or len(corrected) > len(text) * 1.4 + 40):
            break
        if corrected == current:
            break
        current = corrected
    return current


def pratipadartha_text(verse: Verse) -> str:
    return "; ".join(f"{w.word} = {w.meaning}" for w in verse.pratipadartha)


def _pratipadartha_chunks(text: str, max_chars: int = 140) -> list[str]:
    # ~140 source chars balances fewer calls against the 900-token cap.
    # Concise-gloss prompting keeps output down, and any capped/truncated
    # reply is split and redone below, so tail words cannot be dropped.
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


def _word_meanings_from_data(data) -> list[WordMeaning]:
    """Accept compact pairs and common alternate JSON shapes.

    The local model sometimes returns the same pairs under another key
    (for example "pratipadartha") or as a word->meaning object. Those
    replies contain the required meanings; rejecting them only because
    the key differs wastes a verse. Empty replies still fail.
    """
    items = data
    if isinstance(data, dict):
        items = None
        for key in ("w", "words", "pratipadartha", "word_meanings",
                    "pairs", "items", "data"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
        if items is None:
            # Any other list value, or a direct word -> meaning mapping.
            items = next((v for v in data.values() if isinstance(v, list)), None)
        if items is None and data and all(
                isinstance(v, str) for v in data.values()):
            items = [[word, meaning] for word, meaning in data.items()]
    if not isinstance(items, list) or not items:
        keys = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise ValueError(f"pratipadartha JSON has no words list (keys={keys})")
    words: list[WordMeaning] = []
    for item in items:
        if isinstance(item, list) and len(item) == 2:
            words.append(WordMeaning(
                word=str(item[0]).strip(),
                meaning=str(item[1]).strip(),
            ))
        elif isinstance(item, dict):
            words.append(WordMeaning.from_dict(item))
    words = [w for w in words if w.word and w.meaning]
    if not words:
        raise ValueError("pratipadartha words are empty")
    if not any(contains_telugu(w.meaning) for w in words):
        raise ValueError("pratipadartha meanings are not in Telugu")
    return words


PRATIPADARTHA_MAX_TOKENS = 900


def _is_complete_json(text: str) -> bool:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(),
                     flags=re.MULTILINE)
    try:
        json.loads(cleaned)
        return True
    except json.JSONDecodeError:
        return False


def _split_chunk(text: str) -> list[str] | None:
    """Split at the whitespace nearest the middle; None if not splittable."""
    middle = len(text) // 2
    cut = text.rfind(" ", 0, middle + 1)
    if cut <= 0:
        cut = text.find(" ", middle)
    if cut <= 0:
        return None
    parts = [text[:cut].strip(), text[cut:].strip()]
    return parts if all(parts) else None


def _pratipadartha_for_chunk(
    llm,
    chunk: str,
    label: str,
    attempts: int,
    progress: Callable[[str], None] | None,
    depth: int = 0,
) -> list[WordMeaning]:
    if not re.search(r"[\u0900-\u097f]", chunk):
        return []  # verse number/danda-only fragment: no words to gloss
    last: Exception | None = None
    response = ""
    for attempt in range(1, attempts + 1):
        try:
            feedback = ""
            if attempt > 1:
                feedback = (
                    "IMPORTANT: the previous reply was invalid or empty. "
                    "Return ONLY {\"w\": [[\"word\", \"meaning\"]]} "
                    "with at least one pair; do not return {} or another key.")
            system, prompt = prompts.pratipadartha(
                chunk, retry_feedback=feedback)
            response = generate_local(
                llm, system, prompt,
                json_mode=True,
                temperature=0.1 + 0.1 * (attempt - 1),
                max_tokens=PRATIPADARTHA_MAX_TOKENS,
                context_tokens=8192,
            )
            stats = getattr(llm, "last_stats", None) or {}
            capped = (
                stats.get("done_reason") == "length"
                or int(stats.get("output_tokens") or 0)
                >= PRATIPADARTHA_MAX_TOKENS
            )
            # A capped or truncated reply salvages only the pairs that
            # fit; accepting it would drop the chunk's tail words.
            # Split the chunk and redo both halves instead. Salvage is
            # kept only as a last resort for a chunk too small to split.
            if (capped or not _is_complete_json(response)) and depth < 3:
                parts = _split_chunk(chunk) if len(chunk) > 50 else None
                if parts:
                    if progress:
                        progress(f"{label} reply was cut off; splitting "
                                 "chunk so every word is covered")
                    words: list[WordMeaning] = []
                    for part in parts:
                        words.extend(_pratipadartha_for_chunk(
                            llm, part, label, attempts, progress,
                            depth=depth + 1))
                    return words
            return _word_meanings_from_data(parse_json_response(response))
        except LLMUnavailableError:
            raise
        except Exception as exc:  # malformed local-model output: re-ask
            last = ValueError(f"{exc}; response={response[:200]!r}") \
                if response else exc
            if progress and attempt < attempts:
                progress(f"{label} retry {attempt + 1}/{attempts}: {last}")
    raise GenerationError(
        f"{label} failed after {attempts} tries: {last}")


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
        label = f"pratipadartha chunk {index}/{len(chunks)}"
        if progress and len(chunks) > 1:
            progress(label)
        all_words.extend(_pratipadartha_for_chunk(
            llm, chunk, label, attempts, progress))
    verse.pratipadartha = all_words


def ensure_tatparyam(llm, verse: Verse, attempts: int = 3,
                     progress: Callable[[str], None] | None = None) -> None:
    if verse.tatparyam:
        return
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            system, prompt = prompts.tatparyam(
                verse.devanagari, "", pratipadartha_text(verse)
            )
            text = generate_local(
                llm, system, prompt,
                temperature=0.15,
                max_tokens=600,
                context_tokens=8192,
            ).strip()
            if not contains_telugu(text) or word_count(text) < 3:
                raise ValueError("tatparyam is not usable Telugu prose")
            verse.tatparyam = text
            return
        except LLMUnavailableError:
            raise
        except Exception as exc:
            last = exc
            if progress and attempt < attempts:
                progress(f"tatparyam retry {attempt + 1}/{attempts}: {exc}")
    raise GenerationError(f"tatparyam failed after {attempts} tries: {last}")


def summary_target_words(verse: Verse, summary_min_words: int | None) -> int:
    """Muse-style vivaranam: substantially longer than tatparyam.

    The Varuna benchmark showed an ~18% floor produced thin, repetitive
    explanations. A 60% floor gives room for context and teaching while
    still bounding output tokens.
    """
    tatparyam_words = word_count(verse.tatparyam)
    return max(
        summary_min_words or 0,
        tatparyam_words + 1,
        math.ceil(tatparyam_words * 1.6),
    )


def ensure_summary(
    llm,
    verse: Verse,
    summary_min_words: int | None = None,
    attempts: int = 4,
    progress: Callable[[str], None] | None = None,
    context: str = "",
) -> None:
    """Summary must be longer (more words) than the tatparyam -- checked."""
    tatparyam_words = word_count(verse.tatparyam)
    if verse.summary and word_count(verse.summary) > tatparyam_words:
        return
    target = summary_target_words(verse, summary_min_words)
    previous = verse.summary
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            system, prompt = prompts.summary(
                verse.telugu, verse.tatparyam, target, previous_attempt=previous,
                context=context
            )
            text = generate_local(
                llm, system, prompt,
                temperature=0.3,
                # The prompt aims a little above the target word count;
                # size the cap for that aim so a good reply is not cut
                # off mid-sentence.
                max_tokens=min(1100, max(400, (target + 25) * 11)),
                context_tokens=8192,
            ).strip()
            if not contains_telugu(text):
                raise ValueError("summary is not in Telugu")
            if word_count(text) <= tatparyam_words:
                previous = text
                raise ValueError(
                    f"summary {word_count(text)} words <= tatparyam {tatparyam_words} words"
                )
            verse.summary = text
            return
        except LLMUnavailableError:
            raise
        except Exception as exc:
            last = exc
            if progress and attempt < attempts:
                progress(f"vivaranam retry {attempt + 1}/{attempts}: {exc}")
    raise GenerationError(f"summary failed after {attempts} tries: {last}")


def ensure_bhavam(llm, verse: Verse, attempts: int = 3,
                  progress: Callable[[str], None] | None = None) -> None:
    if verse.bhavam:
        return
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            system, prompt = prompts.bhavam_and_note(
                verse.devanagari, verse.tatparyam, verse.summary)
            response = generate_local(
                llm, system, prompt, json_mode=True, temperature=0.2,
                max_tokens=500, context_tokens=8192)
            data = parse_json_response(response)
            if not isinstance(data, dict):
                raise ValueError("bhavam JSON is not an object")
            bhavam = str(data.get("bhavam") or "").strip()
            note = str(data.get("note") or "").strip()
            if not contains_telugu(bhavam) or word_count(bhavam) < 3:
                raise ValueError("bhavam is not usable Telugu")
            verse.bhavam = bhavam
            verse.note = note
            return
        except LLMUnavailableError:
            raise
        except Exception as exc:
            last = exc
            if progress and attempt < attempts:
                progress(f"bhavam retry {attempt + 1}/{attempts}: {exc}")
    raise GenerationError(f"bhavam failed after {attempts} tries: {last}")


def generate_verse(
    llm,
    verse: Verse,
    summary_min_words: int | None = None,
    checkpoint: Callable[[Verse], None] | None = None,
    progress: Callable[[str], None] | None = None,
    context: str = "",
) -> None:
    """Fill missing fields, checkpointing after each completed field."""
    if progress:
        progress("pratipadartha")
    ensure_pratipadartha(llm, verse, progress=progress)
    if checkpoint:
        checkpoint(verse)
    if progress:
        progress("tatparyam")
    ensure_tatparyam(llm, verse, progress=progress)
    if checkpoint:
        checkpoint(verse)
    if progress:
        progress("vivaranam")
    ensure_summary(llm, verse, summary_min_words=summary_min_words,
                   progress=progress, context=context)
    if checkpoint:
        checkpoint(verse)
    if progress:
        progress("bhavam")
    ensure_bhavam(llm, verse, progress=progress)
    if checkpoint:
        checkpoint(verse)
    verse.status = "done"
    verse.error = ""
    if checkpoint:
        checkpoint(verse)
