"""Per-verse language work with validation and re-ask on malformed output.

Default (prompt version 17): one LLM call returns pratipadartha,
tatparyam, vivaranam, bhavam and note as JSON, validated with the same
gates as the older one-call-per-field path, with one retry and then
multi-call fallback. Quality review runs only for mechanically flagged
verses unless full review is chosen. The multi-call path remains for
fallback, partial checkpoints, and explicit generation_mode="multi".

Muse-style notes (prompt version 5): OCR correction first prefilters
lines deterministically and sends only suspicious lines to the LLM for
compact token edits [line, original, corrected] capped at 120 output
tokens / 10 edits (complete-line replies cost ~1000 tokens/page on the
713-page book for near-identical text, and the model filled even a
300-token cap on clean pages), pratipadartha uses compact JSON pairs, prompts avoid repeating a
verse in two scripts, one uniform context size is used for every call,
and vivaranam targets ~18% longer than tatparyam before the prompt aim.
All required stages/fields remain. Pratipadartha chunks are kept small
and a chunk whose reply hits the token cap is split and redone, so a
truncated reply cannot silently drop the tail words of a chunk.

Prompt version 11 quality gates: verse correction applies validated token
edits only, pratipadartha must cover every numbered source token, and
tatparyam/vivaranam/bhavam replies are rejected and re-asked when they
show word-list, grammar-label, copy or length failures.
"""
from __future__ import annotations

import difflib
import json
import math
import re
import unicodedata
from typing import Callable

from . import prompts
from .llm import (LLMError, LLMRepeatLimitError, LLMUnavailableError,
                  generate_local,
                  parse_json_response)
from .models import UNREADABLE, Verse, WordMeaning
from .prose_text import (
    clean_telugu_transcript, clean_transcript_text, dominant_script,
    garbled_transcript_issue, has_repetition_loop,
    is_telugu_text,
    is_tiny_noncontent, is_very_short_source, repair_unclear_markers,
    source_word_count,
    split_sentences, split_translation_chunks, translation_length_issue,
    trim_repetition)
from .quality import bhavam_min_words
from .glossary import glossary_hints
from .parser_grounding import parser_hints
from .transliteration import (
    contains_telugu, devanagari_to_telugu, telugu_to_devanagari,
    word_count)


class GenerationError(RuntimeError):
    pass


def _devanagari_count(text: str) -> int:
    return len(re.findall(r"[\u0900-\u097f]", text or ""))


def _source_letter_count(text: str, source_language: str) -> int:
    if source_language == "english":
        return len(re.findall(r"[A-Za-z]", text or ""))
    if source_language in {"telugu", "telugu-text"}:
        return len(re.findall(r"[\u0c00-\u0c7f]", text or ""))
    return _devanagari_count(text)


def _hints(text: str, source_language: str) -> tuple[str, str]:
    """Parser/glossary hints; Telugu-script source is transliterated
    to Devanagari for lookup, then hints are shown back in Telugu lipi
    so they match the numbered tokens in the prompt."""
    if source_language == "telugu":
        devanagari = telugu_to_devanagari(text)
        return (devanagari_to_telugu(parser_hints(devanagari)),
                devanagari_to_telugu(glossary_hints(devanagari)))
    return parser_hints(text), glossary_hints(text)


def _correction_guardrail(raw_text: str, corrected: str,
                          source_language: str = "sanskrit") -> str:
    """Keep raw OCR if correction deletes text or invents unreadable gaps."""
    raw_dev = _source_letter_count(raw_text, source_language)
    corrected_dev = _source_letter_count(corrected, source_language)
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


class _OcrFallbackError(Exception):
    """Corrected text where some chunk(s) fell back to raw OCR."""
    def __init__(self, text: str, detail: str):
        super().__init__(detail)
        self.text = text
        self.detail = detail


# Compact token edits normally need far fewer output tokens than the
# ~1000-token complete-line replies seen on Sarat's 713-page book.
# Bounded correction (build .5): ONE call per page normally. A reply
# truncated at the cap, or carrying invalid edits, is salvaged and
# ACCEPTED -- build .4 retried the tail/split lines and the extra
# calls (each re-paying prompt evaluation) negated the speedup on
# Sarat's pages 389-395. Split retry is reserved for malformed JSON
# with zero salvageable edits and for repeat-limit recovery.
# Suspicious-line prefilter (build .6): even bounded, the model
# filled the whole 300-token cap on a clean page (0 applied, 2
# invalid, 2m01s for page 396). So clean lines are now never sent:
# a deterministic detector selects only lines likely OCR-damaged,
# and a page with none makes NO LLM call at all. The tighter
# 120-token / 10-edit bound caps the pages that do call.
_OCR_EDIT_MAX_TOKENS = 120
_OCR_EDIT_MAX_EDITS = 10
_OCR_EDIT_SCHEMA = {
    "type": "object",
    "properties": {"edits": {
        "type": "array", "maxItems": _OCR_EDIT_MAX_EDITS,
        "items": {"type": "array", "minItems": 3, "maxItems": 3,
                  "items": {"anyOf": [{"type": "integer"},
                                      {"type": "string"}]}}}},
    "required": ["edits"],
}

# --- Suspicious-line prefilter -------------------------------------
# Deterministic, script-aware, conservative: when uncertain, include
# the line. It can only miss damage that looks like a perfectly
# well-formed word in the right script (a wrong-but-readable letter);
# verse-level correction later rechecks every verse token anyway.
# Clean lines are copied byte-identical and never reach the LLM.
#
# Per-script codepoint sets: independent vowels, dependent vowel
# signs (matras), virama/halant, and nasal/visarga signs.
_SCRIPT_SETS = {
    "devanagari": {
        "range": (0x0900, 0x097F),
        "vowels": set(range(0x0904, 0x0915)) | {0x0960, 0x0961},
        "matras": (set(range(0x093E, 0x094D))
                   | {0x094E, 0x094F, 0x0955, 0x0956, 0x0957,
                      0x0962, 0x0963}),
        "virama": 0x094D,
        "signs": {0x0900, 0x0901, 0x0902, 0x0903},
    },
    "telugu": {
        "range": (0x0C00, 0x0C7F),
        "vowels": set(range(0x0C05, 0x0C15)) | {0x0C60, 0x0C61},
        "matras": (set(range(0x0C3E, 0x0C4D))
                   | {0x0C55, 0x0C56, 0x0C62, 0x0C63}),
        "virama": 0x0C4D,
        "signs": {0x0C00, 0x0C01, 0x0C02, 0x0C03, 0x0C04},
    },
}
# Other Indic scripts appearing in a Devanagari/Telugu book are OCR
# garbage (or a misread glyph), never book text.
_OTHER_INDIC_RANGES = (
    (0x0980, 0x09FF), (0x0A00, 0x0A7F), (0x0A80, 0x0AFF),
    (0x0B00, 0x0B7F), (0x0B80, 0x0BFF), (0x0C80, 0x0CFF),
    (0x0D00, 0x0D7F))


def _expected_script(source_language: str) -> str | None:
    language = (source_language or "").strip().lower()
    if language in {"telugu", "telugu-text", "te"}:
        return "telugu"
    if language in {"sanskrit", "hindi", "sa", "hi"}:
        return "devanagari"
    return None  # english / unknown: generic checks only


def _ocr_line_suspicious(line: str, source_language: str,
                         edge: bool = False) -> bool:
    """True if this OCR line looks damaged enough to send to the LLM.

    ``edge`` marks the first/last non-empty line of the page, where
    running headers, footers and printed page numbers live.
    """
    text = line.strip()
    if not text:
        return False
    # Garbage glyphs anywhere: replacement char, private use (font
    # glyphs OCR could not map), controls, zero-width joiners that
    # scanned OCR only emits around broken conjuncts.
    for char in text:
        code = ord(char)
        if (char == "\ufffd" or 0xE000 <= code <= 0xF8FF
                or code in (0x200C, 0x200D)
                or unicodedata.category(char) == "Cc"):
            return True
    # Repeated characters / tokens / punctuation: OCR stutter.
    if re.search(r"(.)\1{3,}", text):
        return True
    tokens = text.split()
    if any(tokens[i] == tokens[i + 1] == tokens[i + 2]
           for i in range(len(tokens) - 2)):
        return True
    # Very short fragments and bare numbers: page-number, header or
    # broken-line candidates. (Speaker headings land here too; they
    # are one short line in the prompt, cheap insurance.)
    if len(text) <= 8:
        return True
    if re.fullmatch(r"[०-९౦-౯0-9\s।॥|.,:;()\-–—]+", text):
        return True
    if edge and len(text) <= 40 and re.search(r"[०-९౦-౯0-9]", text):
        return True  # header/footer carrying a page number
    # Symbol-heavy lines are scan noise, not text.
    symbols = sum(1 for char in text
                  if not char.isalnum() and not char.isspace()
                  and unicodedata.category(char)[0] not in "LM")
    if symbols > max(4, len(text) * 0.3):
        return True
    # Over-long unspaced tokens: words merged by OCR.
    if any(len(token) > 28 for token in tokens):
        return True
    # Isolated combining marks: a matra/virama separated from its
    # consonant by a space or punctuation is a broken conjunct.
    if any(unicodedata.category(token[0]).startswith("M")
           for token in tokens if token):
        return True

    script = _expected_script(source_language)
    if script is None:
        # English/unknown: non-ASCII letters or digit-letter mixes
        # are the generic damage signals.
        if any(ord(char) > 127 and char.isalpha() for char in text):
            return True
        return any(re.search(r"[A-Za-z][0-9]|[0-9][A-Za-z]", token)
                   for token in tokens)

    sets = _SCRIPT_SETS[script]
    low, high = sets["range"]
    other = _SCRIPT_SETS[
        "telugu" if script == "devanagari" else "devanagari"]
    in_script = sum(1 for char in text if low <= ord(char) <= high)
    if in_script == 0:
        return True  # no book-script text at all on this line
    # Mixed scripts: Latin or the other Indic script inside book
    # text, or any other Indic script glyph.
    if len(re.findall(r"[A-Za-z]", text)) >= 2:
        return True
    olow, ohigh = other["range"]
    if sum(1 for char in text if olow <= ord(char) <= ohigh) >= 2:
        return True
    if any(lo <= ord(char) <= hi for char in text
           for lo, hi in _OTHER_INDIC_RANGES):
        return True
    # Impossible Indic sequences.
    codes = [ord(char) for char in text]
    for prev, code in zip(codes, codes[1:]):
        if code == sets["virama"] and (
                prev in sets["vowels"] or prev in sets["matras"]
                or prev in sets["signs"] or prev == sets["virama"]):
            return True  # halant after vowel/matra/sign/halant
        if code in sets["matras"] and (
                prev in sets["vowels"] or prev in sets["matras"]
                or prev == sets["virama"]):
            return True  # matra after independent vowel/matra/halant
        if code in sets["signs"] and prev == sets["virama"]:
            return True
    # Broken conjunct split by a space: a lone consonant+virama
    # token, or a token ending in virama followed by a one-letter
    # token, is a conjunct OCR tore apart.
    for index, token in enumerate(tokens):
        core = token.strip("।॥|.,;:!?()[]{}\"'")
        if len(core) == 2 and ord(core[1]) == sets["virama"]:
            return True
        if (core and ord(core[-1]) == sets["virama"]
                and index + 1 < len(tokens)
                and len(tokens[index + 1].strip(
                    "।॥|.,;:!?()[]{}\"'")) == 1):
            return True
    return False


def _suspicious_ocr_line_numbers(lines: list[str],
                                 source_language: str) -> list[int]:
    """1-based numbers of lines to send to the correction LLM."""
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    edges = {nonempty[0], nonempty[-1]} if nonempty else set()
    numbers = []
    for index, line in enumerate(lines):
        duplicate = (index > 0 and line.strip()
                     and line.strip() == lines[index - 1].strip())
        if duplicate or _ocr_line_suspicious(
                line, source_language, edge=index in edges):
            numbers.append(index + 1)
    return numbers


def _apply_correction_edits_with_stats(
        raw_text: str, data,
        allowed_lines: set[int] | None = None) -> tuple[str, int, int, int]:
    """Apply validated compact OCR token edits to raw OCR.

    Edit shape: [line_number, original, corrected], where original is
    an exact substring of that line. [line, "", ""] deletes a header/
    footer/page-number line and [line, "", UNREADABLE] marks a line
    with no readable words. Legacy [line, corrected_line] edits are
    still accepted if a model returns them. Unchanged lines -- and
    unchanged parts of changed lines -- stay byte-identical because
    they are copied locally, never regenerated.

    Returns (text, applied, invalid, last_edited_line). Invalid edits
    (hallucinated originals, implausible replacements, complete-line
    rewrites) are counted and skipped, never applied.
    """
    if not isinstance(data, dict) or not isinstance(data.get("edits"), list):
        raise ValueError("OCR correction JSON has no edits list")
    lines = raw_text.split("\n")
    applied = invalid = last_line = 0
    seen: set[tuple] = set()
    for edit in data["edits"][:_OCR_EDIT_MAX_EDITS]:
        if not isinstance(edit, (list, tuple)) or len(edit) not in (2, 3):
            invalid += 1
            continue
        line_no = edit[0]
        if (not isinstance(line_no, int) or isinstance(line_no, bool)
                or line_no < 1 or line_no > len(lines)
                or (allowed_lines is not None
                    and line_no not in allowed_lines)):
            # Edits to lines never sent (clean lines) are invalid:
            # the model cannot have seen them.
            invalid += 1
            continue
        key = tuple(edit)
        if key in seen:
            continue
        seen.add(key)
        original_line = lines[line_no - 1]
        if len(edit) == 2:
            # Legacy complete-line edit.
            corrected = edit[1]
            if (not isinstance(corrected, str) or "\n" in corrected
                    or (original_line.strip() and not corrected.strip())
                    or len(corrected) > max(len(original_line) * 3 + 50,
                                            len(original_line) + 200)):
                invalid += 1
                continue
            if corrected != original_line:
                lines[line_no - 1] = corrected
                applied += 1
                last_line = max(last_line, line_no)
            continue
        original, corrected = edit[1], edit[2]
        if (not isinstance(original, str)
                or not isinstance(corrected, str)
                or "\n" in original or "\n" in corrected):
            invalid += 1
            continue
        if original == "":
            if corrected == "":
                if original_line.strip():
                    lines[line_no - 1] = ""
                    applied += 1
                    last_line = max(last_line, line_no)
                continue
            if corrected == UNREADABLE:
                if original_line.strip() != UNREADABLE:
                    lines[line_no - 1] = UNREADABLE
                    applied += 1
                    last_line = max(last_line, line_no)
                continue
            invalid += 1
            continue
        if (original == corrected
                or len(original) > 80 or len(corrected) > 100
                or len(original.split()) > 6
                or len(corrected.split()) > 8
                or original not in original_line):
            invalid += 1
            continue
        if corrected and len(original) > 2:
            # A correction should recognisably be the same token/phrase,
            # not a hallucinated replacement. Short tokens (punctuation,
            # one wrong letter) are exempt: similarity is meaningless.
            ratio = len(corrected) / len(original)
            if not 0.3 <= ratio <= 2.2 or difflib.SequenceMatcher(
                    None, original, corrected).ratio() < 0.35:
                invalid += 1
                continue
        lines[line_no - 1] = original_line.replace(original, corrected, 1)
        applied += 1
        last_line = max(last_line, line_no)
    return "\n".join(lines), applied, invalid, last_line


def _apply_correction_edits(raw_text: str, data) -> str:
    """Apply validated OCR edits to raw OCR (see stats variant)."""
    return _apply_correction_edits_with_stats(raw_text, data)[0]


def _parse_correction_response(response: str) -> tuple[object, bool]:
    """Parse edit JSON; also report whether it looks truncated.

    A reply cut off at the token cap still contains complete edits
    that parse_json_response salvages; the caller applies those and
    accepts the page (no tail retry).
    """
    text = (response or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text,
                     flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned), False
    except json.JSONDecodeError:
        pass
    data = parse_json_response(response)  # salvages complete edits
    incomplete = not cleaned.endswith(("}", "]"))
    return data, incomplete


def _correct_split_halves(llm, lines, log, source_language,
                          temperature, repeat_penalty, depth) -> str:
    """Retry compact correction on each half; combine in order."""
    mid = len(lines) // 2
    parts, errors = [], []
    for half in (lines[:mid], lines[mid:]):
        try:
            parts.append(_correct_compact_lines(
                llm, half, log, source_language, temperature,
                repeat_penalty, depth + 1))
        except _OcrFallbackError as exc:
            parts.append(exc.text)
            errors.append(exc.detail)
    text = "\n".join(parts)
    if errors:
        raise _OcrFallbackError(text, "; ".join(errors))
    return text


def _correct_compact_lines(llm, lines, log, source_language,
                           temperature, repeat_penalty,
                           depth: int = 0,
                           retry_feedback: str = "",
                           use_schema: bool = True) -> str:
    """Bounded compact token-edit correction: at most one call.

    Only deterministically suspicious lines are sent (build .6
    prefilter); clean lines are copied byte-identical, and a page
    with no suspicious lines makes no LLM call at all. Sent lines
    keep their original page line numbers, and edits naming any
    other line are invalid. Truncated replies salvage their complete valid edits and are
    accepted; invalid edits are skipped and accepted. Neither
    triggers a tail/split retry (build .4 did, and the extra calls
    each re-paid prompt evaluation, negating the speedup). Split
    retry happens only for malformed JSON with zero salvageable
    edits; repeat-limit recovery is the wrapper's job. There is no
    full-page rewrite fallback. A chunk that stays unusable falls
    back to its raw OCR via _OcrFallbackError so the page is flagged
    and the book continues. Context stays 8192, uniform with every
    other call on the same model, so Ollama never reloads between
    correction/generation. Temperature is forced to 0: correction
    is deterministic proofreading, and sampling only produced
    invalid/runaway edit lists.
    """
    raw_text = "\n".join(lines)
    suspicious = _suspicious_ocr_line_numbers(lines, source_language)
    if not suspicious:
        if log:
            log("  OCR correction skipped: no suspicious lines "
                f"({len(lines)} clean line(s) copied unchanged, "
                "no LLM call)")
        return raw_text
    numbered = "\n".join(
        f"{number}|{lines[number - 1]}" for number in suspicious)
    system, prompt = prompts.ocr_correction_edits(
        numbered, source_language, retry_feedback=retry_feedback)
    try:
        response = generate_local(
            llm, system, prompt,
            json_mode=True,
            json_schema=_OCR_EDIT_SCHEMA if use_schema else None,
            temperature=0.0, repeat_penalty=repeat_penalty,
            max_tokens=_OCR_EDIT_MAX_TOKENS,
            context_tokens=8192,
        )
        stats = getattr(llm, "last_stats", None) or {}
        data, incomplete = _parse_correction_response(response)
        corrected, applied, invalid, _last_line = \
            _apply_correction_edits_with_stats(
                raw_text, data, allowed_lines=set(suspicious))
    except (LLMUnavailableError, LLMRepeatLimitError):
        # Infrastructure failure / repetition abort is not malformed
        # content; the wrapper retries this page split with safer
        # settings. Never make another doomed call here.
        raise
    except LLMError:
        # e.g. an older Ollama rejecting the structured-output
        # schema: one bounded retry in plain JSON mode, never a
        # split-retry cascade repeating the same rejection.
        if use_schema:
            if log:
                log("  OCR correction schema rejected; retrying once "
                    "in plain JSON mode")
            return _correct_compact_lines(
                llm, lines, log, source_language, temperature,
                repeat_penalty, depth, retry_feedback,
                use_schema=False)
        raise _OcrFallbackError(
            raw_text, "compact OCR correction LLM error; raw OCR "
            "used for these lines")
    except Exception as exc:
        # Malformed JSON with zero salvageable edits (parse raised)
        # or a reply with no edits list: the only content failure
        # that still earns a split retry, and only once deep.
        if len(lines) > 6 and depth < 1:
            if log:
                log(f"  OCR compact-edit reply unusable ({exc}); "
                    "retrying compact on split lines")
            return _correct_split_halves(
                llm, lines, log, source_language, temperature,
                repeat_penalty, depth)
        if depth == 0 and not retry_feedback and len(lines) <= 6:
            return _correct_compact_lines(
                llm, lines, log, source_language, temperature,
                repeat_penalty, depth + 1,
                retry_feedback=(
                    "\nYour previous reply was not valid compact JSON "
                    "token edits. Return ONLY "
                    '{"edits": [[line_number, "original", '
                    '"corrected"]]} with original copied exactly '
                    "from its line, or {\"edits\": []}.\n"))
        raise _OcrFallbackError(
            raw_text,
            f"compact OCR correction unusable ({exc}); raw OCR used "
            "for these lines") from exc
    truncated = bool(
        incomplete
        or stats.get("done_reason") == "length"
        or int(stats.get("output_tokens") or 0) >= _OCR_EDIT_MAX_TOKENS)
    if log:
        note = f", {invalid} invalid skipped" if invalid else ""
        if truncated:
            note += ", reply truncated, salvaged edits accepted"
        elif invalid:
            note += ", accepted"
        log(f"  OCR correction compact edits: {applied} applied{note} "
            f"({len(suspicious)}/{len(lines)} suspicious line(s) sent)")
    # Accept as-is: no tail retry for truncation, no split retry for
    # invalid/too-many edits. Uncorrected remainder keeps raw OCR,
    # which verse-level correction later rechecks anyway.
    return corrected


def _correct_ocr_page_once(llm, raw_text: str, max_chars: int = 6000,
                           log: Callable[[str], None] | None = None,
                           source_language: str = "sanskrit",
                           temperature: float = 0.0,
                           repeat_penalty: float | None = None) -> str:
    """Correct one page with compact token edits.

    Unchanged text is copied locally instead of being regenerated
    token by token. Long pages chunk at line boundaries. Guardrail:
    if correction deletes most source letters or invents unreadable
    gaps, keep the raw OCR instead.
    """
    if len(raw_text) <= max_chars:
        corrected = _correct_compact_lines(
            llm, raw_text.split("\n"), log, source_language,
            temperature, repeat_penalty)
        return _correction_guardrail(raw_text, corrected, source_language)
    chunks, current = [], ""
    for para in raw_text.split("\n"):
        if len(current) + len(para) + 1 > max_chars and current:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current:
        chunks.append(current)
    parts, errors = [], []
    for chunk in chunks:
        text, error = correct_ocr_page_with_status(
            llm, chunk, max_chars, log=log,
            source_language=source_language,
            temperature=temperature, repeat_penalty=repeat_penalty)
        parts.append(text)
        if error:
            errors.append(error)
    if errors:
        raise _OcrFallbackError("\n".join(parts), "; ".join(errors))
    return "\n".join(parts)


def _correct_lines_safer(llm, lines, max_chars, log, source_language):
    """Correct lines at temp 0 + repeat penalty, splitting on repeat.

    Returns (text, error_or_None); a chunk that still repeats at small
    size falls back to its raw OCR lines, order preserved.
    """
    raw = "\n".join(lines)
    try:
        return _correct_ocr_page_once(
            llm, raw, max_chars, log=log, source_language=source_language,
            temperature=0.0, repeat_penalty=1.3), None
    except _OcrFallbackError as exc:
        return exc.text, exc.detail
    except LLMRepeatLimitError as exc:
        if len(lines) > 4:
            mid = len(lines) // 2
            left, left_error = _correct_lines_safer(
                llm, lines[:mid], max_chars, log, source_language)
            right, right_error = _correct_lines_safer(
                llm, lines[mid:], max_chars, log, source_language)
            errors = [e for e in (left_error, right_error) if e]
            return left + "\n" + right, "; ".join(errors) or None
        return raw, (f"token repeat limit persisted after split/safer "
                     f"retry ({exc}); raw OCR used for these lines")


def correct_ocr_page_with_status(
        llm, raw_text: str, max_chars: int = 6000,
        log: Callable[[str], None] | None = None,
        source_language: str = "sanskrit",
        temperature: float = 0.0,
        repeat_penalty: float | None = None) -> tuple[str, str | None]:
    """Correct one page; repeat-limit never stops the book.

    On a token-repeat abort the page is retried split into halves at
    temperature 0 with a repeat penalty (recursively split if needed).
    Lines that still repeat keep raw OCR and the returned error marks
    the page failed/flagged for Resume/retry-failed, while remaining
    pages continue. True LLM unavailability still raises.
    """
    try:
        return _correct_ocr_page_once(
            llm, raw_text, max_chars, log=log,
            source_language=source_language, temperature=temperature,
            repeat_penalty=repeat_penalty), None
    except _OcrFallbackError as exc:
        return exc.text, exc.detail
    except LLMRepeatLimitError as exc:
        if log:
            log(f"  OCR correction token repeat limit on this page "
                f"({exc}); retrying split into halves at temperature 0 "
                "with repeat penalty, continuing (no Ollama restart "
                "needed)")
        lines = raw_text.split("\n")
        if len(lines) >= 4:
            mid = len(lines) // 2
            left, left_error = _correct_lines_safer(
                llm, lines[:mid], max_chars, log, source_language)
            right, right_error = _correct_lines_safer(
                llm, lines[mid:], max_chars, log, source_language)
            corrected = left + "\n" + right
            errors = [e for e in (left_error, right_error) if e]
            error = "; ".join(errors) or None
        else:
            corrected, error = _correct_lines_safer(
                llm, lines, max_chars, log, source_language)
        corrected = _correction_guardrail(raw_text, corrected,
                                          source_language)
        if log:
            log("  OCR correction recovered after repeat limit by "
                "split/safer retry; continuing" if not error else
                f"  OCR correction repeat limit: {error}; page marked "
                "failed/flagged with raw-OCR fallback, continuing with "
                "remaining pages")
        return corrected, error


def correct_ocr_page(llm, raw_text: str, max_chars: int = 6000,
                     log: Callable[[str], None] | None = None,
                     source_language: str = "sanskrit") -> str:
    text, _error = correct_ocr_page_with_status(
        llm, raw_text, max_chars, log=log, source_language=source_language)
    return text


# Verse correction bound (build .7): Sarat's 4137-verse book was at
# 982/4081 verse corrections in 155m (~9/min aggregate, ~5.7h left)
# because EVERY verse got up to two passes capped at 700 tokens.
# Same lesson as page correction .6: clean verses make no call, and
# suspicious verses get one bounded call (120 tokens / 10 edits).
_VERSE_EDIT_MAX_TOKENS = 120
_VERSE_EDIT_MAX_EDITS = 10
_VERSE_EDIT_SCHEMA = {
    "type": "object",
    "properties": {"edits": {
        "type": "array", "maxItems": _VERSE_EDIT_MAX_EDITS,
        "items": {"type": "array", "minItems": 2, "maxItems": 2,
                  "items": {"type": "string"}}}},
    "required": ["edits"],
}


def _verse_suspicious(text: str, source_language: str = "sanskrit") -> bool:
    """True if a verse looks OCR-damaged enough to send to the LLM.

    Reuses the page-correction line detector (build .6) per verse
    line, without the page-edge header rule (verse numbers are part
    of the verse). Conservative: uncertain -> suspicious. It can
    only miss a wrong-but-well-formed letter on a clean-looking
    verse; page correction already had its pass at those lines.
    """
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return False
    for index, line in enumerate(lines):
        if index and line.strip() == lines[index - 1].strip():
            return True  # duplicated line: OCR stutter
        if _ocr_line_suspicious(line, source_language, edge=False):
            return True
    return False


def _apply_verse_token_edits_with_stats(text: str, data) -> tuple[str, int]:
    """Apply only validated [original, corrected] token edits.

    Full-verse rewrites caused regressions in clean words between runs.
    Edit-only correction makes unchanged tokens byte-identical by
    construction; hallucinated originals and implausible replacements are
    ignored rather than copied into the book. At most 10 edits apply.
    Returns (text, applied_count).
    """
    if not isinstance(data, dict) or not isinstance(data.get("edits"), list):
        raise ValueError("verse correction JSON has no edits list")
    tokens = prompts.source_tokens(text)
    max_edits = min(_VERSE_EDIT_MAX_EDITS,
                    max(2, math.ceil(len(tokens) * 0.35)))
    current = text
    applied = 0
    for edit in data["edits"]:
        if applied >= max_edits:
            break
        if not isinstance(edit, list) or len(edit) != 2:
            continue
        original = str(edit[0]).strip().strip("।॥|.,;:!?()[]{}\"'")
        corrected = str(edit[1]).strip().strip("।॥|.,;:!?()[]{}\"'")
        if (not original or not corrected or original == corrected
                or any(char.isspace() for char in original + corrected)
                or not re.search(r"[\u0905-\u0939\u0958-\u0961]", corrected)
                or corrected == UNREADABLE):
            continue
        if not (0.5 <= len(corrected) / max(1, len(original)) <= 1.8):
            continue
        if difflib.SequenceMatcher(None, original, corrected).ratio() < 0.4:
            continue
        pattern = re.compile(
            rf"(?<![\u0900-\u097f]){re.escape(original)}"
            rf"(?![\u0900-\u097f])")
        current, count = pattern.subn(corrected, current, count=1)
        applied += count
    return current, applied


def _apply_verse_token_edits(text: str, data) -> str:
    return _apply_verse_token_edits_with_stats(text, data)[0]


def correct_verse_text(llm, text: str, context: str = "",
                       log: Callable[[str], None] | None = None,
                       source_language: str = "sanskrit") -> str:
    """Verse-level OCR correction, bounded (build .7).

    Clean verses (no suspicious line) make NO LLM call and are
    returned byte-identical. Suspicious verses get ONE pass capped
    at 120 output tokens / 10 edits with a JSON schema; truncated
    replies salvage their complete edits (parse_json_response) and
    are accepted. A second pass runs only if the first applied
    edits AND the verse still looks suspicious. Repeat-limit gets
    one safer retry; schema rejection one plain-JSON retry; other
    failures keep the page-corrected text.
    """
    if not _verse_suspicious(text, source_language):
        if log:
            log("  verse correction skipped: no suspicious lines "
                "(clean verse copied unchanged, no LLM call)")
        return text
    current = text
    for _pass in range(2):
        system, prompt = prompts.verse_correction(current, context)

        def _call(repeat_penalty=None, use_schema=True):
            return generate_local(
                llm, system, prompt, json_mode=True,
                json_schema=_VERSE_EDIT_SCHEMA if use_schema else None,
                temperature=0.0, repeat_penalty=repeat_penalty,
                max_tokens=_VERSE_EDIT_MAX_TOKENS,
                context_tokens=8192)

        try:
            try:
                response = _call()
            except LLMRepeatLimitError:
                response = _call(repeat_penalty=1.3)
            except LLMUnavailableError:
                raise
            except LLMError:
                # e.g. older Ollama rejecting structured output:
                # one bounded retry in plain JSON mode. (Unavailable
                # and repeat-limit are LLMError subclasses handled
                # above / re-raised below, never swallowed here.)
                response = _call(use_schema=False)
            corrected, applied = _apply_verse_token_edits_with_stats(
                current, parse_json_response(response))
        except LLMUnavailableError:
            raise
        except Exception:
            break  # keep the safer page-corrected text
        if not applied or corrected == current:
            break
        current = corrected
        if not _verse_suspicious(current, source_language):
            break  # second pass only if still suspicious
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


_GRAMMAR_LABELS = (
    "కృత్", "క్రియా", "ప్రత్యయం", "వ్యాకరణ", "సంజ్ఞ",
    "కర్మధారయ", "karmadharaya", "grammar label",
)


def _normalise_telugu(text: str) -> str:
    return re.sub(r"[^ఀ-౿]", "", text or "")


def _validate_word_meaning(word: WordMeaning) -> None:
    if not contains_telugu(word.word) or not contains_telugu(word.meaning):
        raise ValueError(
            f"pratipadartha entry is not Telugu: {word.word} = {word.meaning}")
    if _normalise_telugu(word.word) == _normalise_telugu(word.meaning):
        raise ValueError(
            f"pratipadartha meaning repeats the word itself: {word.word}")
    if any(label in word.meaning for label in _GRAMMAR_LABELS):
        raise ValueError(
            f"pratipadartha gives a grammar label, not a meaning: "
            f"{word.word} = {word.meaning}")


def _word_meanings_from_data(data, chunk: str = "",
                             strict: bool = True) -> list[WordMeaning]:
    """Parse indexed pratipadartha and verify complete token coverage.

    Alternate list keys are still accepted, but every entry must carry its
    numbered source-token index. That makes skipped, invented and
    reordered words detectable instead of silently entering the book.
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
            items = next((v for v in data.values() if isinstance(v, list)), None)
    if not isinstance(items, list) or not items:
        keys = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise ValueError(f"pratipadartha JSON has no words list (keys={keys})")

    indexed: list[tuple[int, WordMeaning]] = []
    for item in items:
        if isinstance(item, list) and len(item) == 3:
            index, word, meaning = item
            if not isinstance(index, int) or isinstance(index, bool):
                raise ValueError(
                    f"pratipadartha token index is not an integer: {item!r}")
            indexed.append((index, WordMeaning(
                word=str(word).strip(), meaning=str(meaning).strip())))
        elif isinstance(item, dict) and "token" in item:
            meaning = WordMeaning.from_dict(item)
            indexed.append((int(item["token"]), meaning))
        else:
            raise ValueError(
                "pratipadartha entries must be "
                "[token_number, word, meaning] triples")
    indexed = [(index, word) for index, word in indexed
               if word.word and word.meaning]
    if not indexed:
        raise ValueError("pratipadartha words are empty")
    for _index, word in indexed:
        if strict:
            _validate_word_meaning(word)
        elif not contains_telugu(word.word) or not contains_telugu(word.meaning):
            raise ValueError(
                f"pratipadartha entry is not Telugu: {word.word} = {word.meaning}")

    tokens = prompts.source_tokens(chunk)
    if tokens:
        indexes = [index for index, _word in indexed]
        if indexes != sorted(indexes):
            raise ValueError(
                f"pratipadartha token indexes are out of order: {indexes}")
        missing = sorted(set(range(1, len(tokens) + 1)) - set(indexes))
        extra = sorted(set(indexes) - set(range(1, len(tokens) + 1)))
        if missing or extra:
            raise ValueError(
                f"pratipadartha token coverage incomplete; "
                f"missing={missing}, extra={extra}, tokens={tokens}")
        # Long compounds must actually be split, not glossed as one blob.
        unsplit = [tokens[index - 1] for index, token in enumerate(tokens, 1)
                   if len(token) >= 13 and indexes.count(index) < 2]
        if strict and unsplit:
            raise ValueError(
                f"pratipadartha did not split long compound token(s): {unsplit}")
    return [word for _index, word in indexed]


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
    source_language: str = "sanskrit",
) -> list[WordMeaning]:
    if not re.search(r"[\u0900-\u097f\u0c00-\u0c7f]", chunk):
        return []  # verse number/danda-only fragment: no words to gloss
    last: Exception | None = None
    response = ""
    for attempt in range(1, attempts + 1):
        try:
            feedback = ""
            if attempt > 1:
                feedback = (
                    "IMPORTANT: the previous reply failed validation: "
                    f"{last}. Return ONLY "
                    "{\"w\": [[token_number, \"word\", \"meaning\"]]} "
                    "covering every numbered token in order; do not return "
                    "{} , unindexed pairs, tautologies or grammar labels.")
            parser_hint, glossary_hint = _hints(chunk, source_language)
            system, prompt = prompts.pratipadartha(
                chunk, retry_feedback=feedback,
                parser_hints=parser_hint,
                glossary_hints=glossary_hint,
                source_language=source_language)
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
                            depth=depth + 1,
                            source_language=source_language))
                    return words
            try:
                return _word_meanings_from_data(
                    parse_json_response(response), chunk)
            except ValueError:
                if attempt == attempts:
                    # Best-effort fallback for any book: complete token
                    # coverage in Telugu is better than failing the whole
                    # verse over an unsplit compound/tautology.
                    words = _word_meanings_from_data(
                        parse_json_response(response), chunk, strict=False)
                    if progress:
                        progress(f"{label}: accepting complete-coverage "
                                 "pratipadartha after quality retries")
                    return words
                raise
        except LLMUnavailableError:
            raise
        except LLMRepeatLimitError as exc:
            raise GenerationError(
                f"{label} token repeat limit; falling back: {exc}") from exc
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
        try:
            all_words.extend(_pratipadartha_for_chunk(
                llm, chunk, label, attempts, progress,
                source_language=verse.source_language or "sanskrit"))
        except GenerationError:
            # Generic last resort for any book: gloss token by token so
            # one difficult compound cannot fail the whole verse.
            if progress:
                progress(f"{label}: falling back to per-token pratipadartha")
            for token in prompts.source_tokens(chunk):
                try:
                    all_words.extend(_pratipadartha_for_chunk(
                        llm, token, label, attempts, progress,
                        source_language=verse.source_language
                        or "sanskrit"))
                except GenerationError:
                    all_words.append(WordMeaning(
                        token if verse.source_language == "telugu"
                        else devanagari_to_telugu(token),
                        "[అర్థం తయారుకాలేదు — సరిచూడండి]"))
    verse.pratipadartha = all_words


def _validate_telugu_prose(text: str, label: str) -> None:
    if not contains_telugu(text) or word_count(text) < 3:
        raise ValueError(f"{label} is not usable Telugu prose")
    if text.count("అంటే") >= 2 or text.count(" = ") >= 2:
        raise ValueError(f"{label} repeats a word-by-word list")
    if any(label_text in text for label_text in _GRAMMAR_LABELS):
        raise ValueError(f"{label} contains a grammar label instead of meaning")
    if re.search(r"(?:ప్రతిపదార్థం|తాత్పర్యం|వివరణ|భావం)\s*:", text):
        raise ValueError(f"{label} includes a field heading")


def ensure_tatparyam(llm, verse: Verse, attempts: int = 3,
                     progress: Callable[[str], None] | None = None,
                     context: str = "") -> None:
    if verse.tatparyam:
        return
    last: Exception | None = None
    last_usable = ""
    for attempt in range(1, attempts + 1):
        try:
            feedback = ""
            if attempt > 1:
                feedback = (
                    "IMPORTANT: the previous reply failed validation: "
                    f"{last}. Rewrite as connected Telugu prose, preserving "
                    "speaker, subject, verb, object, vocative, negation "
                    "and question form.")
            parser_hint, glossary_hint = _hints(
                verse.devanagari, verse.source_language or "sanskrit")
            system, prompt = prompts.tatparyam(
                verse.devanagari, "", pratipadartha_text(verse),
                context=context, retry_feedback=feedback,
                parser_hints=parser_hint,
                glossary_hints=glossary_hint,
                source_language=verse.source_language or "sanskrit",
            )
            text = generate_local(
                llm, system, prompt,
                temperature=0.15,
                max_tokens=600,
                context_tokens=8192,
            ).strip()
            if contains_telugu(text) and word_count(text) >= 3:
                last_usable = text
            _validate_telugu_prose(text, "tatparyam")
            verse_words = {
                _normalise_telugu(word)
                for word in (verse.telugu or "").split()
                if _normalise_telugu(word)}
            text_words = [
                _normalise_telugu(word) for word in text.split()
                if _normalise_telugu(word)]
            copied = sum(1 for word in text_words if word in verse_words)
            if copied >= 5 and copied >= len(text_words) * 0.4:
                raise ValueError(
                    "tatparyam repeats the transliterated verse instead of "
                    "giving its meaning")
            verse.tatparyam = text
            return
        except LLMUnavailableError:
            raise
        except LLMRepeatLimitError as exc:
            last = exc
            if progress:
                progress(f"tatparyam token repeat limit; using best-effort "
                         "fallback for this verse only, continuing")
            break
        except Exception as exc:
            last = exc
            if progress and attempt < attempts:
                progress(f"tatparyam retry {attempt + 1}/{attempts}: {exc}")
    if last_usable:
        if progress:
            progress("tatparyam: accepting best usable Telugu after retries")
        verse.tatparyam = last_usable
        return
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
    feedback = ""
    last: Exception | None = None
    last_usable = ""
    for attempt in range(1, attempts + 1):
        try:
            system, prompt = prompts.summary(
                verse.telugu, verse.tatparyam, target, previous_attempt=previous,
                context=context, retry_feedback=feedback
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
            if contains_telugu(text) and word_count(text) > tatparyam_words:
                last_usable = text
            _validate_telugu_prose(text, "vivaranam")
            if word_count(text) <= tatparyam_words:
                previous = text
                feedback = ""
                raise ValueError(
                    f"summary {word_count(text)} words <= tatparyam {tatparyam_words} words"
                )
            similarity = difflib.SequenceMatcher(
                None, _normalise_telugu(verse.tatparyam),
                _normalise_telugu(text)).ratio()
            if similarity > 0.82:
                previous = ""
                feedback = (
                    "IMPORTANT: the previous vivaranam mostly copied the "
                    "tatparyam. Explain it in fresh simple Telugu, using "
                    "only the verse and supplied context; do not invent a "
                    "speaker, event or outcome.")
                raise ValueError(
                    f"vivaranam mostly copies tatparyam (similarity {similarity:.2f})")
            verse.summary = text
            return
        except LLMUnavailableError:
            raise
        except LLMRepeatLimitError as exc:
            last = exc
            if progress:
                progress("vivaranam token repeat limit; using best-effort "
                         "fallback for this verse only, continuing")
            break
        except Exception as exc:
            last = exc
            if "words <=" not in str(exc) and "mostly copies" not in str(exc):
                previous = ""
                feedback = (
                    "IMPORTANT: the previous reply failed validation: "
                    f"{exc}. Rewrite in fresh connected Telugu prose.")
            if progress and attempt < attempts:
                progress(f"vivaranam retry {attempt + 1}/{attempts}: {exc}")
    if last_usable:
        if progress:
            progress("vivaranam: accepting best usable Telugu after retries")
        verse.summary = last_usable
        return
    raise GenerationError(f"summary failed after {attempts} tries: {last}")


def _validate_bhavam_text(tatparyam: str, bhavam: str,
                          vivaranam: str = "") -> None:
    """Detailed bhavam gate: usable Telugu at/above the detailed floor,
    no grammar labels, no mere copy of tatparyam/vivaranam."""
    if not contains_telugu(bhavam) or word_count(bhavam) < 2:
        raise ValueError("bhavam is not usable Telugu")
    if any(label in bhavam for label in _GRAMMAR_LABELS):
        raise ValueError("bhavam contains a grammar label")
    minimum = bhavam_min_words(tatparyam, vivaranam)
    if word_count(bhavam) < minimum:
        raise ValueError(
            f"bhavam too short: {word_count(bhavam)} words, detailed "
            f"bhavam needs at least {minimum} words (aim 80-150 words "
            "in 4-7 sentences, at least as long as vivaranam)")
    for label, other in (("tatparyam", tatparyam),
                         ("vivaranam", vivaranam)):
        if other:
            similarity = difflib.SequenceMatcher(
                None, _normalise_telugu(other),
                _normalise_telugu(bhavam)).ratio()
            if similarity > 0.82:
                raise ValueError(
                    f"bhavam mostly copies {label} "
                    f"(similarity {similarity:.2f})")


def ensure_bhavam(llm, verse: Verse, attempts: int = 3,
                  progress: Callable[[str], None] | None = None,
                  context: str = "", force: bool = False) -> None:
    """Detailed bhavam; best usable Telugu is kept after retries.

    force=True regenerates even when a (short) bhavam already exists;
    the caller passes a candidate copy when the old bhavam must be
    preserved on failure.
    """
    if verse.bhavam and not force:
        return
    minimum = bhavam_min_words(verse.tatparyam, verse.summary)
    last: Exception | None = None
    last_usable = ("", "")
    for attempt in range(1, attempts + 1):
        try:
            feedback = ""
            if attempt > 1:
                feedback = (
                    "IMPORTANT: the previous reply failed validation: "
                    f"{last}. Bhavam is the detailed description: write "
                    f"at least {minimum} Telugu words (aim 80-150 words "
                    "in 4-7 sentences, at least as long as vivaranam), "
                    "explaining context, speaker intent, how the ideas "
                    "relate, and spiritual/philosophical implication, "
                    "without copying tatparyam/vivaranam or inventing "
                    "names/events.")
            system, prompt = prompts.bhavam_and_note(
                verse.devanagari, verse.tatparyam, verse.summary,
                retry_feedback=feedback,
                source_language=verse.source_language or "sanskrit",
                context=_compact_context(context))
            response = generate_local(
                llm, system, prompt, json_mode=True, temperature=0.2,
                max_tokens=1100, context_tokens=8192)
            data = parse_json_response(response)
            if not isinstance(data, dict):
                raise ValueError("bhavam JSON is not an object")
            bhavam = str(data.get("bhavam") or "").strip()
            note = str(data.get("note") or "").strip()
            if (contains_telugu(bhavam) and word_count(bhavam) >= 2
                    and not any(label in bhavam
                                for label in _GRAMMAR_LABELS)
                    and word_count(bhavam) > word_count(last_usable[0])):
                last_usable = (bhavam, note)
            _validate_bhavam_text(verse.tatparyam, bhavam, verse.summary)
            verse.bhavam = bhavam
            verse.note = note or verse.note
            return
        except LLMUnavailableError:
            raise
        except LLMRepeatLimitError as exc:
            last = exc
            if progress:
                progress(f"bhavam token repeat limit; using best-effort "
                         "fallback for this verse only, continuing")
            break
        except Exception as exc:
            last = exc
            if progress and attempt < attempts:
                progress(f"bhavam retry {attempt + 1}/{attempts}: {exc}")
    if last_usable[0]:
        if progress:
            progress("bhavam: accepting best usable Telugu after retries "
                     f"({word_count(last_usable[0])} words; detailed "
                     f"minimum is {minimum})")
        verse.bhavam = last_usable[0]
        verse.note = last_usable[1] or verse.note
        return
    raise GenerationError(f"bhavam failed after {attempts} tries: {last}")


def review_verse_fields(llm, verse: Verse, context: str = "",
                        progress: Callable[[str], None] | None = None) -> None:
    """Generic draft-review-revise pass; keep draft if review is invalid."""
    try:
        parser_hint, glossary_hint = _hints(
            verse.devanagari, verse.source_language or "sanskrit")
        system, prompt = prompts.review_fields(
            verse.devanagari, pratipadartha_text(verse), verse.tatparyam,
            verse.summary, verse.bhavam, context=_compact_context(context),
            parser_hints=parser_hint,
            glossary_hints=glossary_hint,
            source_language=verse.source_language or "sanskrit")
        response = generate_local(
            llm, system, prompt, json_mode=True, temperature=0.1,
            max_tokens=2600, context_tokens=8192)
        data = parse_json_response(response)
        if not isinstance(data, dict):
            raise ValueError("review JSON is not an object")
        tatparyam = str(data.get("tatparyam") or "").strip()
        vivaranam = str(data.get("vivaranam") or "").strip()
        bhavam = str(data.get("bhavam") or "").strip()
        _validate_telugu_prose(tatparyam, "tatparyam")
        _validate_telugu_prose(vivaranam, "vivaranam")
        if word_count(vivaranam) <= word_count(tatparyam):
            raise ValueError("review vivaranam is not longer than tatparyam")
        _validate_bhavam_text(tatparyam, bhavam, vivaranam)
        reviewed_words: list[WordMeaning] = []
        for part in str(data.get("pratipadartha") or "").split(";"):
            if "=" in part:
                word, meaning = part.split("=", 1)
                if word.strip() and meaning.strip():
                    reviewed_words.append(WordMeaning(word.strip(), meaning.strip()))
        if len(reviewed_words) < max(1, len(verse.pratipadartha) * 0.8):
            raise ValueError("review pratipadartha lost too many entries")
        for word in reviewed_words:
            _validate_word_meaning(word)
        verse.pratipadartha = reviewed_words
        verse.tatparyam = tatparyam
        verse.summary = vivaranam
        verse.bhavam = bhavam
        if progress:
            progress("quality review applied")
    except LLMUnavailableError:
        raise
    except Exception as exc:
        if progress:
            progress(f"quality review kept draft: {exc}")


def _compact_context(context: str) -> str:
    """Trim repeated context before sending it to the model.

    The passage window repeats this verse (already in the prompt) and
    ten full neighbouring verses. Keep chapter/speaker and neighbour
    beginnings for syntax/speaker tracking; drop the duplicate verse.
    """
    lines = []
    for line in (context or "").splitlines():
        stripped = line.strip()
        if stripped.startswith(">>>"):
            head = stripped.split(" ", 2)
            label = " ".join(head[:2])
            speaker = ""
            match = re.search(r"\[[^\]]+\]", stripped)
            if match:
                speaker = f" {match.group(0)}"
            lines.append(f">>> {label.split(' ', 1)[-1]}{speaker} (this verse)")
        elif len(line) > 120 and re.match(r"\s*\d+\.\d+", line):
            lines.append(line[:120].rstrip() + " …")
        else:
            lines.append(line)
    return "\n".join(lines)


def _validate_tatparyam_text(verse: Verse, text: str) -> None:
    _validate_telugu_prose(text, "tatparyam")
    verse_words = {
        _normalise_telugu(word)
        for word in (verse.telugu or "").split()
        if _normalise_telugu(word)}
    text_words = [
        _normalise_telugu(word) for word in text.split()
        if _normalise_telugu(word)]
    copied = sum(1 for word in text_words if word in verse_words)
    if copied >= 5 and copied >= len(text_words) * 0.4:
        raise ValueError(
            "tatparyam repeats the transliterated verse instead of "
            "giving its meaning")


def _validate_vivaranam_text(tatparyam: str, text: str) -> None:
    _validate_telugu_prose(text, "vivaranam")
    if word_count(text) <= word_count(tatparyam):
        raise ValueError(
            f"summary {word_count(text)} words <= tatparyam "
            f"{word_count(tatparyam)} words")
    similarity = difflib.SequenceMatcher(
        None, _normalise_telugu(tatparyam),
        _normalise_telugu(text)).ratio()
    if similarity > 0.82:
        raise ValueError(
            f"vivaranam mostly copies tatparyam (similarity {similarity:.2f})")


def _mechanical_flags(verse: Verse) -> list[str]:
    """Quality flags a review pass could plausibly fix (not source flags)."""
    from .quality import NON_RERUN_FLAGS, quality_flags
    return [flag for flag in quality_flags(verse)
            if flag not in NON_RERUN_FLAGS]


def _resolve_review_mode(review_mode: str | None,
                         quality_review: bool) -> str:
    if review_mode:
        mode = review_mode.strip().lower()
        if mode not in {"flagged", "full", "none"}:
            raise GenerationError(f"unknown review mode: {review_mode!r}")
        return mode
    return "flagged" if quality_review else "none"


def _single_call_verse(
    llm,
    verse: Verse,
    summary_min_words: int | None = None,
    progress: Callable[[str], None] | None = None,
    context: str = "",
) -> bool:
    """One LLM call for all fields; True only if every gate passes.

    Two attempts total (initial + one retry with validation feedback);
    the caller falls back to the multi-call path after that, so a model
    that cannot hold the combined JSON still completes the verse with
    the older per-field retries/best-effort rules. Fields are assigned
    only after the whole reply validates, so fallback starts clean.
    """
    last: Exception | None = None
    for attempt in range(1, 3):
        feedback = ""
        if attempt > 1:
            feedback = (
                "IMPORTANT: the previous reply failed validation: "
                f"{last}. Return ONLY the complete JSON object with "
                "every numbered token covered in order (split long "
                "compounds), connected-prose tatparyam, vivaranam "
                "longer than tatparyam, and bhavam as the detailed "
                "description (aim 80-150 words, at least as long as "
                "vivaranam).")
        parser_hint, glossary_hint = _hints(
            verse.devanagari, verse.source_language or "sanskrit")
        system, prompt = prompts.single_verse(
            verse.devanagari, context=_compact_context(context),
            summary_min_words=summary_min_words,
            retry_feedback=feedback,
            parser_hints=parser_hint,
            glossary_hints=glossary_hint,
            source_language=verse.source_language or "sanskrit")
        try:
            response = generate_local(
                llm, system, prompt, json_mode=True,
                temperature=0.15 + 0.1 * (attempt - 1),
                # Typical verse with detailed bhavam: ~1200-1800
                # output tokens for all fields.
                max_tokens=min(4200, max(2400, len(verse.devanagari) * 14)),
                context_tokens=8192)
            data = parse_json_response(response)
            if not isinstance(data, dict):
                raise ValueError("single-call JSON is not an object")
            words = _word_meanings_from_data(data, verse.devanagari)
            tatparyam = str(data.get("tatparyam") or "").strip()
            vivaranam = str(data.get("vivaranam")
                            or data.get("summary") or "").strip()
            bhavam = str(data.get("bhavam") or "").strip()
            note = str(data.get("note") or "").strip()
            _validate_tatparyam_text(verse, tatparyam)
            _validate_vivaranam_text(tatparyam, vivaranam)
            _validate_bhavam_text(tatparyam, bhavam, vivaranam)
        except LLMUnavailableError:
            raise
        except LLMRepeatLimitError as exc:
            last = exc
            if progress:
                progress("single-call token repeat limit; falling back "
                         "to per-field generation for this verse")
            break
        except Exception as exc:
            last = exc
            if progress and attempt < 2:
                progress(f"single-call retry 2/2: {exc}")
            continue
        verse.pratipadartha = words
        verse.tatparyam = tatparyam
        verse.summary = vivaranam
        verse.bhavam = bhavam
        verse.note = note
        return True
    if progress:
        progress(f"single-call generation invalid after retry ({last}); "
                 "falling back to per-field generation")
    return False



def generate_verse(
    llm,
    verse: Verse,
    summary_min_words: int | None = None,
    checkpoint: Callable[[Verse], None] | None = None,
    progress: Callable[[str], None] | None = None,
    context: str = "",
    quality_review: bool = True,
    review_llm=None,
    generation_mode: str = "single",
    review_mode: str | None = None,
) -> None:
    """Fill missing fields, checkpointing after each completed stage.

    generation_mode="single" (default): one call for all fields when
    the verse has no checkpointed fields yet, one retry, then the
    per-field path. Partial checkpoints keep the per-field path so
    finished fields are never regenerated. review_mode="flagged"
    (default) reviews only mechanically flagged verses; "full"
    reviews every verse; "none" never reviews.
    """
    mode = (generation_mode or "single").strip().lower()
    if mode not in {"single", "multi"}:
        raise GenerationError(f"unknown generation mode: {generation_mode!r}")
    review = _resolve_review_mode(review_mode, quality_review)
    has_fields = bool(verse.pratipadartha or verse.tatparyam
                      or verse.summary or verse.bhavam)
    done_single = False
    if mode == "single" and not has_fields:
        if progress:
            progress("single-call pratipadartha/tatparyam/vivaranam/bhavam")
        done_single = _single_call_verse(
            llm, verse, summary_min_words=summary_min_words,
            progress=progress, context=context)
        if done_single and checkpoint:
            checkpoint(verse)
    if not done_single:
        if progress:
            progress("pratipadartha")
        ensure_pratipadartha(llm, verse, progress=progress)
        if checkpoint:
            checkpoint(verse)
        if progress:
            progress("tatparyam")
        ensure_tatparyam(llm, verse, progress=progress, context=context)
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
        ensure_bhavam(llm, verse, progress=progress, context=context)
        if checkpoint:
            checkpoint(verse)
    if review == "full":
        if progress:
            progress("quality review (full)")
        review_verse_fields(review_llm or llm, verse, context=context,
                            progress=progress)
        if checkpoint:
            checkpoint(verse)
    elif review == "flagged":
        flags = _mechanical_flags(verse)
        if flags:
            if progress:
                progress(f"quality review (flagged: {', '.join(flags)})")
            review_verse_fields(review_llm or llm, verse, context=context,
                                progress=progress)
            if checkpoint:
                checkpoint(verse)
        elif progress:
            progress("quality review skipped (no mechanical flags)")
    verse.status = "done"
    verse.error = ""
    if checkpoint:
        checkpoint(verse)

def _clean_translation(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:telugu)?\s*|\s*```$", "", text,
                  flags=re.MULTILINE).strip()
    text = re.sub(
        r"^(?:తెలుగు అనువాదం|అనువాదం|Translation)\s*:\s*", "", text)
    if len(text) >= 2 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1].strip()
    return text


def _finish_prose(verse, text, progress, checkpoint, source):
    # Deterministic mantra/marker cleanup: transliterate any leftover
    # Devanagari mantra span to Telugu lipi, drop isolated foreign
    # fragments, and cap unclear markers by actual source quality.
    text = repair_unclear_markers(text or "", source,
                                  verse.source_language or "hindi")
    text = re.sub(r"[\u0900-\u097f]+(?:\s+[\u0900-\u097f]+)*",
                  lambda m: devanagari_to_telugu(m.group(0)), text)
    text = clean_transcript_text(text)
    verse.translation = text
    verse.telugu = text
    verse.pratipadartha = []
    verse.tatparyam = ""
    verse.summary = ""
    verse.bhavam = ""
    verse.status = "done"
    verse.error = ""
    if progress:
        progress(f"translation {source_word_count(source)} -> "
                 f"{word_count(text)} words")
    if checkpoint:
        checkpoint(verse)


def _translate_chunk(llm, chunk, language, context, cleanup_transcript,
                     attempts, progress, depth=0):
    """Translate one chunk; returns (text, usable_but_flagged)."""
    last = None
    last_usable = ""
    max_tokens = max(220, min(800, int(len(chunk) * 1.4) + 80))
    for attempt in range(1, attempts + 1):
        try:
            feedback = ""
            if attempt > 1:
                feedback = (
                    "IMPORTANT: the previous reply failed validation: "
                    f"{last}. Return only the complete Telugu translation, "
                    f"about {source_word_count(chunk)} words (similar "
                    "length to the source), with no repetition, summary "
                    "or commentary.")
            system, prompt = prompts.translate_paragraph(
                chunk, language, context=_compact_context(context),
                retry_feedback=feedback,
                cleanup_transcript=cleanup_transcript)
            text = trim_repetition(_clean_translation(generate_local(
                llm, system, prompt, temperature=0.15,
                max_tokens=max_tokens, context_tokens=8192)))
            if contains_telugu(text) and word_count(text) >= 2:
                last_usable = text
            if not contains_telugu(text) or word_count(text) < 2:
                raise ValueError("translation is not usable Telugu")
            if re.search(r"(?:ప్రతిపదార్థం|తాత్పర్యం|వివరణ|భావం)\s*:", text):
                raise ValueError("translation includes a verse-field heading")
            if has_repetition_loop(text):
                raise ValueError("translation contains a repetition loop")
            issue = translation_length_issue(chunk, text)
            if issue:
                raise ValueError(issue)
            return text, False
        except LLMUnavailableError:
            raise
        except LLMRepeatLimitError as exc:
            last = exc
            if progress:
                progress("translation token repeat limit; splitting/"
                         "best-effort fallback for this chunk only")
            break
        except Exception as exc:
            last = exc
            if progress and attempt < attempts:
                progress(f"translation retry {attempt + 1}/{attempts}: {exc}")
    # Chunk fallback: split smaller once before accepting/ failing.
    if depth == 0 and len(chunk) > 220:
        pieces = split_translation_chunks(chunk, limit=210)
        if len(pieces) > 1:
            if progress:
                progress(f"translation chunk fallback: {len(pieces)} "
                         "smaller chunk(s)")
            out, flagged = [], False
            for piece in pieces:
                text, piece_flagged = _translate_chunk(
                    llm, piece, language, context, cleanup_transcript,
                    attempts, progress, depth=depth + 1)
                out.append(text)
                flagged = flagged or piece_flagged
            return " ".join(out), flagged
    if last_usable:
        if progress:
            progress(f"translation accepted best usable Telugu "
                     f"(flagged: {last})")
        return last_usable, True
    raise GenerationError(
        f"translation failed after {attempts} tries: {last}")



def _cleanup_issue(source: str, cleaned: str) -> str:
    """'' if an LLM transcript cleanup stayed constrained, else why."""
    src_words = source_word_count(source)
    dst_words = word_count(cleaned)
    if not contains_telugu(cleaned):
        return "cleanup is not Telugu"
    if "\ufffd" in cleaned or garbled_transcript_issue(
            cleaned, "telugu"):
        return "cleanup still looks garbled"
    if has_repetition_loop(cleaned):
        return "cleanup contains a repetition loop"
    if src_words >= 4:
        ratio = dst_words / src_words
        if ratio < 0.7 or ratio > 1.3:
            return (f"cleanup changed length too much ({src_words} -> "
                    f"{dst_words} words)")
    if src_words >= 8:
        similarity = difflib.SequenceMatcher(
            None, clean_transcript_text(source), cleaned).ratio()
        if similarity < 0.35:
            return "cleanup rewrote the text instead of proofreading it"
    return ""


def _cleanup_telugu_chunk(llm, chunk, context, attempts, progress):
    """One constrained cleanup call; falls back to the original text."""
    original = clean_telugu_transcript(chunk)
    if source_word_count(chunk) < 4:
        return original
    last = None
    max_tokens = max(220, min(800, int(len(chunk) * 1.4) + 80))
    for attempt in range(1, attempts + 1):
        try:
            feedback = ""
            if attempt > 1:
                feedback = (f"IMPORTANT: the previous reply failed: "
                            f"{last}. Return the same text corrected, "
                            f"about {source_word_count(chunk)} words.")
            system, prompt = prompts.cleanup_telugu_transcript(
                clean_transcript_text(chunk),
                context=_compact_context(context),
                retry_feedback=feedback)
            text = clean_telugu_transcript(trim_repetition(
                _clean_translation(generate_local(
                    llm, system, prompt, temperature=0.1,
                    max_tokens=max_tokens, context_tokens=8192))))
            issue = _cleanup_issue(chunk, text)
            if issue:
                raise ValueError(issue)
            return text
        except LLMUnavailableError:
            raise
        except LLMRepeatLimitError as exc:
            last = exc
            break
        except Exception as exc:
            last = exc
            if progress and attempt < attempts:
                progress(f"transcript cleanup retry "
                         f"{attempt + 1}/{attempts}: {exc}")
    if progress:
        progress(f"transcript cleanup kept original text ({last})")
    return original

def translate_paragraph(
    llm,
    verse: Verse,
    context: str = "",
    progress: Callable[[str], None] | None = None,
    checkpoint: Callable[[Verse], None] | None = None,
    quality_review: bool = True,
    review_llm=None,
    attempts: int = 3,
    review_mode: str | None = None,
    cleanup_transcript: bool = False,
) -> None:
    """Translate/clean one prose paragraph faithfully into Telugu.

    Telugu source (selected or dominant Telugu script) is never
    LLM-rewritten/translated: deterministic cleanup, plus optional
    constrained proofreading (cleanup_transcript, default on for
    YouTube) that must keep the same length/meaning or the original
    is kept. Other languages are
    translated in sentence-boundary chunks with a length-ratio gate.
    """
    source = verse.source_text or verse.devanagari
    language = verse.source_language or "english"
    if is_tiny_noncontent(source):
        verse.translation = source.strip()
        verse.telugu = verse.translation
        verse.status = "done"
        verse.error = ""
        if progress:
            progress("tiny non-content paragraph preserved as-is "
                     "(no translation needed)")
        if checkpoint:
            checkpoint(verse)
        return
    telugu_source = is_telugu_text(source, language)
    if not telugu_source:
        # Label/script mismatch (e.g. language says Telugu but the
        # paragraph is Tamil-script Whisper output): translate from
        # the script actually present, never passthrough or fail fast.
        script_name, script_ratio = dominant_script(source)
        if script_ratio >= 0.5 and script_name not in {"", "latin"}:
            language = script_name
    if verse.translation and not telugu_source and (
            contains_telugu(verse.translation)
            or is_very_short_source(source)) and not \
            translation_length_issue(source, verse.translation) and not \
            has_repetition_loop(verse.translation):
        verse.telugu = verse.translation
        verse.status = "done"
        verse.error = ""
        return
    if verse.translation and progress and (
            telugu_source or translation_length_issue(
                source, verse.translation)
            or has_repetition_loop(verse.translation)):
        progress("previous translation replaced (Telugu-source "
                 "passthrough / implausible length / repetition repair)")
    verse.translation = ""
    if telugu_source:
        # Mixed Telugu + other-language sentences: keep Telugu sentences
        # exactly (cleaned), translate only the rest; on failure keep
        # the original sentence honestly instead of failing the book.
        sentences = split_sentences(source) or [source.strip()]
        out = []
        for sentence in sentences:
            if is_telugu_text(sentence) or \
                    is_tiny_noncontent(sentence) or \
                    is_very_short_source(sentence):
                if cleanup_transcript and is_telugu_text(sentence) \
                        and not is_tiny_noncontent(sentence):
                    # Constrained proofreading only (spelling/
                    # punctuation, same length/meaning, validated,
                    # original kept on any failure) -- never a rewrite.
                    for chunk in split_translation_chunks(sentence):
                        out.append(_cleanup_telugu_chunk(
                            llm, chunk, context, attempts, progress))
                else:
                    out.append(clean_telugu_transcript(sentence))
                continue
            try:
                text, _flagged = _translate_chunk(
                    llm, sentence, language, context,
                    cleanup_transcript, attempts, progress)
                out.append(text)
            except LLMUnavailableError:
                raise
            except Exception as exc:
                if progress:
                    progress(f"mixed-language sentence kept as-is ({exc})")
                out.append(sentence.strip())
        text = clean_telugu_transcript(" ".join(out))
        if progress:
            progress("Telugu transcript cleaned (constrained "
                     "spelling/punctuation proofread, same length)"
                     if cleanup_transcript else
                     "Telugu source preserved without LLM rewrite "
                     "(deterministic cleanup only)")
        _finish_prose(verse, text, progress, checkpoint, source)
        return
    if is_very_short_source(source):
        text = ""
        try:
            system, prompt = prompts.translate_paragraph(
                source, language, context=_compact_context(context),
                cleanup_transcript=cleanup_transcript)
            text = trim_repetition(_clean_translation(generate_local(
                llm, system, prompt, temperature=0.15,
                max_tokens=200, context_tokens=8192)))
        except LLMUnavailableError:
            raise
        except Exception as exc:
            if progress:
                progress(f"short paragraph kept as-is ({exc})")
        _finish_prose(verse, text or source.strip(), progress,
                      checkpoint, source)
        return
    chunks = split_translation_chunks(source)
    if len(chunks) > 1 and progress:
        progress(f"translation in {len(chunks)} chunk(s) "
                 f"({source_word_count(source)} source words)")
    parts = []
    for chunk in chunks:
        text, _flagged = _translate_chunk(
            llm, chunk, language, context, cleanup_transcript,
            attempts, progress)
        parts.append(text)
    verse.translation = trim_repetition(" ".join(parts))
    verse.telugu = verse.translation
    if checkpoint:
        checkpoint(verse)
    review = _resolve_review_mode(review_mode, quality_review)
    flags = _mechanical_flags(verse) if review == "flagged" else []
    if review == "full" or flags:
        if progress:
            progress("translation quality review"
                     + (f" (flagged: {', '.join(flags)})" if flags else " (full)"))
        try:
            system, prompt = prompts.review_translation(
                source, verse.translation, language,
                context=_compact_context(context),
                cleanup_transcript=cleanup_transcript)
            reviewed = trim_repetition(_clean_translation(generate_local(
                review_llm or llm, system, prompt, temperature=0.1,
                max_tokens=max(300, min(1600, int(len(source) * 1.4) + 120)),
                context_tokens=8192)))
            if contains_telugu(reviewed) and word_count(reviewed) >= 2 \
                    and not translation_length_issue(source, reviewed) \
                    and not has_repetition_loop(reviewed):
                verse.translation = reviewed
                verse.telugu = reviewed
            elif progress:
                progress("translation review kept draft "
                         "(reviewed text failed length/repetition check)")
        except LLMUnavailableError:
            raise
        except Exception as exc:
            if progress:
                progress(f"translation review kept draft: {exc}")
    _finish_prose(verse, verse.translation, progress, checkpoint, source)
