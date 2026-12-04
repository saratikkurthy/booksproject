"""Separate prompts per task. Kept in one place so they can be tuned and
versioned (PROMPT_VERSION) without touching pipeline code.

Prompt version 4 is the token-diet revision: OCR correction returns only
changed lines, pratipadartha uses compact JSON pairs, and prompts do not
repeat the same verse in both Devanagari and Telugu where one script is
sufficient. The required stages and output fields are unchanged.
"""

SYSTEM = (
    "Faithful Sanskrit/Hindi-to-Telugu scholar. Never invent or borrow "
    "text; mark unreadable source plainly."
)


def ocr_correction_edits(numbered_lines: str) -> tuple[str, str]:
    """Ask for line edits only, so unchanged OCR is not regenerated."""
    return SYSTEM, f"""Correct OCR errors in these numbered Devanagari lines.

Rules:
- Fix broken conjuncts, wrong characters and obvious OCR mistakes only.
- Return ONLY JSON: {{"edits": [[line_number, "complete corrected line"]]}}
- Include only changed lines; omit unchanged lines.
- Do not translate, summarise, shorten, add, remove, merge, split or
  reorder lines. Preserve danda marks (। ॥), verse numbers and headings.
- Keep imperfect Devanagari as-is rather than deleting it. Use exactly
  [verse text not readable in source] ONLY for a line with no readable
  Devanagari words at all.
- If nothing needs correction, return {{"edits": []}}.

Lines:
{numbered_lines}"""


def ocr_correction(raw_page_text: str) -> tuple[str, str]:
    """Full-page correction fallback if line-edit JSON is unusable."""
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


def pratipadartha(verse_devanagari: str, verse_telugu: str = "") -> tuple[str, str]:
    # verse_telugu is accepted for call-site compatibility but intentionally
    # not sent: repeating the verse in a second script costs prompt tokens.
    return SYSTEM, f"""Give pratipadartha (word-by-word meaning) for this verse.

Verse (Devanagari): {verse_devanagari}

Rules:
- Split sandhi where needed; list words in verse order.
- Each pair is [word in Telugu lipi, meaning in Telugu].
- Cover every word of the verse; do not skip words.
- Keep each meaning concise, usually 1-6 Telugu words; no commentary.
- Output ONLY valid JSON in exactly this shape:
{{"w": [["...", "..."]]}}"""


def tatparyam(
    verse_devanagari: str,
    verse_telugu: str = "",
    pratipadartha_text: str = "",
) -> tuple[str, str]:
    # Compatibility: older callers passed (devanagari, telugu, meanings).
    # Only Devanagari + meanings are sent to the model.
    return SYSTEM, f"""Give the tatparyam (full meaning) of this verse in Telugu prose.

Verse (Devanagari): {verse_devanagari}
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
    # Aim above the minimum, not at it: on Sarat's Mac the old wording
    # ("at least N words, but do not pad") repeatedly produced summaries
    # a few words short of the tatparyam, and each retry regenerated the
    # whole vivaranam (~1 minute at dense-32B speed). A concrete aim
    # range a little above the floor costs a few extra words once and
    # avoids most of those retries. The requirement itself is unchanged:
    # vivaranam must still be longer than tatparyam, and that is checked.
    aim_low = -(-min_words * 112 // 100)  # ceil(min_words * 1.12)
    aim_high = -(-min_words * 125 // 100)  # ceil(min_words * 1.25)
    retry_note = ""
    if previous_attempt:
        previous_words = len(previous_attempt.split())
        add_words = max(8, min_words - previous_words
                        + -(-min_words * 12 // 100))
        retry_note = (
            f"\nYour previous attempt was too short ({previous_words} words; "
            f"at least {min_words} are required). Rewrite it expanded: keep "
            f"its content and add at least {add_words} more words of simple "
            "explanation, examples from daily life if apt, and context. "
            "Return the full expanded explanation, not only the added part:\n"
            f"{previous_attempt}\n"
        )
    return SYSTEM, f"""Write a simple expanded explanation (vivaranam) in Telugu
so a common reader easily understands this verse.

Verse (Telugu lipi): {verse_telugu}
Tatparyam: {tatparyam_text}
{retry_note}
Rules:
- Very simple Telugu, as if explaining to a neighbour.
- MUST be longer than the tatparyam: write at least {min_words} words.
  Aim for about {aim_low}-{aim_high} words, a few sentences more than
  the tatparyam. Do not write fewer than {min_words} words.
- Explain who is speaking, the situation, and what the verse teaches.
- Stay faithful; do not contradict the tatparyam.
- Output only the Telugu explanation, no heading."""


def image_prompt(tatparyam_text: str, summary_text: str) -> tuple[str, str]:
    return SYSTEM, f"""Describe one visual scene from this verse for an image generator.

Tatparyam: {tatparyam_text}
Explanation: {summary_text}

Output ONLY one English sentence naming who is present, where they are,
what physical action is happening, and the period setting. Prefer one
clear focal subject or a small group, faces visible, hands natural, and
period-accurate clothing/objects. Avoid abstract concepts, glowing
effects, crowds, modern objects, and impossible anatomy. No style words,
no text or letters in the scene."""


def image_caption(summary_text: str) -> tuple[str, str]:
    return SYSTEM, f"""Write a one-line Telugu caption for an illustration of this scene.

Explanation: {summary_text}

Output only the Telugu caption, at most 15 words."""
