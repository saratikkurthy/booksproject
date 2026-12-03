"""Separate prompts per task. Kept in one place so they can be tuned and
versioned (PROMPT_VERSION) without touching pipeline code."""

SYSTEM = (
    "You are a careful Sanskrit/Hindi to Telugu scholar preparing a draft "
    "Telugu book. Be faithful to the source verse. Never invent verses, "
    "never borrow text from another edition, and say so plainly when the "
    "source is not readable."
)


def ocr_correction(raw_page_text: str) -> tuple[str, str]:
    return SYSTEM, f"""Correct OCR errors in this Devanagari page text.

Rules:
- Fix broken conjuncts, wrong characters and obvious OCR mistakes only.
- Preserve every line, line breaks, danda marks (। ॥), verse numbers and headings.
- Do not translate, summarise, shorten, add, remove or reorder text.
- Keep imperfect Devanagari as-is rather than deleting it. Use exactly
  [verse text not readable in source] ONLY for a line with no readable
  Devanagari words at all.
- Output only the corrected Devanagari text, nothing else.

OCR text:
{raw_page_text}"""


def pratipadartha(verse_devanagari: str, verse_telugu: str) -> tuple[str, str]:
    return SYSTEM, f"""Give pratipadartha (word-by-word meaning) for this verse.

Verse (Devanagari): {verse_devanagari}
Verse (Telugu lipi): {verse_telugu}

Rules:
- Split sandhi where needed; list words in verse order.
- "word" must be the word in Telugu lipi. "meaning" must be its meaning in Telugu.
- Cover every word of the verse; do not skip words.
- Output ONLY valid JSON in exactly this shape:
{{"words": [{{"word": "...", "meaning": "..."}}]}}"""


def tatparyam(verse_devanagari: str, verse_telugu: str, pratipadartha_text: str) -> tuple[str, str]:
    return SYSTEM, f"""Give the tatparyam (full meaning) of this verse in Telugu prose.

Verse (Devanagari): {verse_devanagari}
Verse (Telugu lipi): {verse_telugu}
Word meanings: {pratipadartha_text}

Rules:
- Faithful to the verse; clear, correct Telugu; one short paragraph.
- Do not add commentary, stories or information not in the verse.
- Output only the Telugu tatparyam, no heading."""


def summary(
    verse_telugu: str,
    tatparyam_text: str,
    min_words: int,
    previous_attempt: str = "",
) -> tuple[str, str]:
    retry_note = ""
    if previous_attempt:
        retry_note = (
            "\nYour previous attempt was too short. Expand it with simple "
            f"explanation, examples from daily life if apt, and context:\n{previous_attempt}\n"
        )
    return SYSTEM, f"""Write a simple expanded explanation (vivaranam) in Telugu
so a common reader easily understands this verse.

Verse (Telugu lipi): {verse_telugu}
Tatparyam: {tatparyam_text}
{retry_note}
Rules:
- Very simple Telugu, as if explaining to a neighbour.
- MUST be longer than the tatparyam: write at least {min_words} words.
- Explain who is speaking, the situation, and what the verse teaches.
- Stay faithful; do not contradict the tatparyam.
- Output only the Telugu explanation, no heading."""


def image_prompt(tatparyam_text: str, summary_text: str) -> tuple[str, str]:
    return SYSTEM, f"""Describe one visual scene from this verse for an image generator.

Tatparyam: {tatparyam_text}
Explanation: {summary_text}

Output ONLY one English sentence naming who is present, where they are,
and what action is happening. No style words, no text or letters in the scene."""


def image_caption(summary_text: str) -> tuple[str, str]:
    return SYSTEM, f"""Write a one-line Telugu caption for an illustration of this scene.

Explanation: {summary_text}

Output only the Telugu caption, at most 15 words."""
