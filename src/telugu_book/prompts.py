"""Separate prompts per task. Kept in one place so they can be tuned and
versioned (PROMPT_VERSION) without touching pipeline code.

Prompt version 5 follows the Muse Varuna Purana book pattern: original
Devanagari and Telugu lipi, pratipadartha, tatparyam, context-aware
vivaranam, detailed bhavam description, and an honesty note only for doubtful readings.

Prompt version 16 adds bundled offline glossary hints (common function
words/pronouns/verbs) to pratipadartha, tatparyam and review prompts.

Prompt version 17 adds single-call verse generation: one JSON reply with
pratipadartha + tatparyam + vivaranam + bhavam + note, with the verse,
context and hints sent once instead of repeated in five calls.

Prompt version 11 adds measurable quality gates: verse correction returns
token edits only (unchanged words cannot regress), pratipadartha entries
carry source-token indexes so coverage can be verified, and tatparyam /
vivaranam prompts explicitly preserve speaker, syntax and context limits.
"""
from __future__ import annotations

import re

SYSTEM = (
    "Faithful Sanskrit/Hindi-to-Telugu scholar. Never invent or borrow "
    "text; mark unreadable source plainly."
)

_LANGUAGE_NAMES = {
    "sanskrit": "Sanskrit/Hindi Devanagari",
    "telugu": "Telugu-script Sanskrit",
    "telugu-text": "Telugu",
    "hindi": "Hindi Devanagari",
    "english": "English",
    # Whisper/caption language codes that may be auto-detected for a
    # YouTube transcript. Any other code is named generically below.
    "sa": "Sanskrit", "hi": "Hindi", "te": "Telugu", "en": "English",
    "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
    "bn": "Bengali", "ur": "Urdu", "gu": "Gujarati", "pa": "Punjabi",
    "or": "Odia", "as": "Assamese", "ne": "Nepali",
}


def language_name(source_language: str) -> str:
    language = (source_language or "english").strip().lower()
    if language in _LANGUAGE_NAMES:
        return _LANGUAGE_NAMES[language]
    return language.replace("-", " ").replace("_", " ").title() or "English"


def _system_for(source_language: str) -> str:
    if source_language == "english":
        return ("Faithful English-to-Telugu translator. Never invent or "
                "borrow text; mark unreadable source plainly.")
    if source_language == "hindi":
        return ("Faithful Hindi-to-Telugu translator. Never invent or "
                "borrow text; mark unreadable source plainly.")
    if source_language == "telugu-text":
        return ("Faithful Telugu OCR proofreader. Never invent, "
                "translate or borrow text; mark unreadable source "
                "plainly.")
    if source_language == "telugu":
        return ("Faithful Telugu-script Sanskrit-to-Telugu scholar. "
                "Never invent or borrow text; mark unreadable source "
                "plainly.")
    if source_language not in {"sanskrit", "auto", ""}:
        return (f"Faithful {language_name(source_language)}-to-Telugu "
                "translator. Never invent or borrow text; mark "
                "unreadable source plainly.")
    return SYSTEM


# Bhavam is the detailed description (Sarat, 2026-12-07), not a short
# essence: it is normally the longest explanatory field.
BHAVAM_RULES = """detailed inner meaning/description in Telugu, aim
  80-150 words in 4-7 sentences for a normal verse (shorter only if the
  verse itself is very short), at least as long as the vivaranam.
  Explain the context, the speaker's intent, how the ideas in the verse
  relate to each other, and the spiritual/philosophical implication and
  essence. Use only this verse and the supplied same-book context; never
  invent names, events or facts, never merely copy or rephrase the
  tatparyam/vivaranam, and never use grammar labels."""


def ocr_correction_edits(numbered_lines: str,
                         source_language: str = "sanskrit",
                         retry_feedback: str = "") -> tuple[str, str]:
    """Ask for compact token edits only.

    The previous format returned the complete corrected line for every
    changed line; on Sarat's 713-page book the model changed nearly
    every line, so each page cost ~1000 output tokens (4-5 minutes)
    for text almost identical to the raw OCR. Token edits
    [line, original, corrected] keep the reply to the few words that
    actually change, and unchanged text stays byte-identical locally.
    Only deterministically suspicious lines are sent (clean lines are
    copied locally, no LLM call), keeping their original page line
    numbers; the reply is capped at 10 edits / 120 output tokens.
    """
    language = _LANGUAGE_NAMES.get(source_language, "Devanagari")
    return _system_for(source_language), f"""Correct OCR errors in these numbered {language} lines. Only lines that look OCR-damaged are shown; their numbers are the original page line numbers. Edit only these lines.

Return ONLY compact JSON token edits:
{{"edits": [[line_number, "original", "corrected"]]}}

Rules:
- At most 10 edits, the most obvious OCR errors only. If a word is
  merely doubtful or readable, leave it: do not list it. Stop after
  10 edits even if more could be made.
- Include ONLY a token or short phrase that must change. "original"
  must be copied exactly as a substring of that numbered line;
  "corrected" is its replacement. Never return a complete line and
  never repeat unchanged words: unchanged text is copied locally.
- Fix broken conjuncts, wrong characters and obvious OCR mistakes
  only. Do not edit a readable word, punctuation or spacing merely
  to restyle it, and do not translate, summarise, shorten, merge,
  split or reorder lines. Preserve numbers and headings.
- To join or split words, make the short phrase the "original"
  (for example ["शौन काद्या", "शौनकाद्या"] as one edit on its line).
- Keep imperfect text as-is rather than deleting it. Preserve a
  doubtful printed reading exactly; do not silently emend it.
- Running header, footer or printed page-number line only: return
  [line_number, "", ""] to delete that line, unless the text is
  Telugu scanned-book text, where headings and printed page numbers
  are part of the book and must be kept.
- A line with no readable words at all: return
  [line_number, "", "[verse text not readable in source]"].
- If nothing needs correction, return {{"edits": []}}.
{retry_feedback}
Lines:
{numbered_lines}"""


def ocr_correction(raw_page_text: str,
                   source_language: str = "sanskrit") -> tuple[str, str]:
    """Full-page correction prompt (legacy; compact token edits are the live path)."""
    language = _LANGUAGE_NAMES.get(source_language, "Devanagari")
    return _system_for(source_language), f"""Correct OCR errors in this {language} page text.

Rules:
- Fix broken conjuncts, wrong characters and obvious OCR mistakes only.
- Preserve every line, line breaks, punctuation, numbers and headings.
- Do not translate, summarise, shorten, add, remove or reorder text.
- Keep imperfect text as-is rather than deleting it. Use exactly
  [verse text not readable in source] ONLY for a line with no readable
  words at all.
- Preserve a doubtful printed reading exactly; do not silently emend it.
- Remove running headers, footers and printed page numbers only,
  unless the text is Telugu scanned-book text, where headings and
  printed page numbers are part of the book and must be kept.
- Output only the corrected text, nothing else.

OCR text:
{raw_page_text}"""


def source_tokens(text: str) -> list[str]:
    """Whitespace tokens containing a Devanagari/Telugu letter, trimmed.

    Shared by the pratipadartha prompt and its coverage validator so both
    sides number exactly the same source words.
    """
    tokens = []
    for raw in (text or "").split():
        token = raw.strip("।॥|.,;:!?()[]{}\"'")
        if re.search(r"[\u0905-\u0939\u0958-\u0961\u0c05-\u0c39"
                      r"\u0c58-\u0c61]", token):
            tokens.append(token)
    return tokens


def verse_correction(verse_devanagari: str, context: str = "") -> tuple[str, str]:
    return SYSTEM, f"""Correct OCR errors in this single Devanagari verse.

Return ONLY JSON token edits:
{{"edits": [["original_token", "corrected_token"]]}}

Rules:
- At most 10 edits: the most obvious OCR errors only.
- Include ONLY tokens that must change. Copy each original_token exactly
  as it appears in the verse, without punctuation. Never rewrite the
  whole verse: unchanged words must stay byte-for-byte identical.
- Fix OCR character errors so every word is real, grammatically valid
  Sanskrit/Hindi in context. If a word is not a valid word, or breaks the
  grammar/metre, infer the intended word from context: dropped initial अ,
  wrong conjunct, split word, or one wrong letter are common OCR errors.
  Check similar-looking letters carefully:
  ध/घ/ग्य, भ/म, व/ब, श/स, ण/न, and dropped anusvara/visarga.
- Use the neighbouring-verse context only to judge grammar and intended
  words; do not copy text from it into this verse.
- If a digital-text reference for the page is given, cross-check consonants
  against it; its matras may be damaged, so do not copy it blindly.
- Do not add, remove, merge, split or reorder words or lines. A corrected
  token is one token, similar in length to the original.
- Do not translate, explain, modernise or silently emend a doubtful printed
  reading; if a word is genuinely doubtful, leave it unchanged.
- If nothing needs correction, return {{"edits": []}}.

Context:
{context}

Verse:
{verse_devanagari}"""


def pratipadartha(verse_devanagari: str, verse_telugu: str = "",
                  retry_feedback: str = "", parser_hints: str = "",
                  glossary_hints: str = "",
                  source_language: str = "sanskrit") -> tuple[str, str]:
    # verse_telugu is accepted for call-site compatibility but intentionally
    # not sent: repeating the verse in a second script costs prompt tokens.
    tokens = source_tokens(verse_devanagari)
    numbered = "\n".join(
        f"{index}. {token}" for index, token in enumerate(tokens, 1))
    script = "Telugu script" if source_language == "telugu" else "Devanagari"
    return _system_for(source_language), f"""Give pratipadartha (word-by-word meaning) for this verse.

Verse ({script}): {verse_devanagari}
Numbered source tokens:
{numbered}
Local Sanskrit parser split hints (advisory; reject a wrong split):
{parser_hints or "none"}
Bundled glossary hints for common words (advisory; reject a gloss that
does not fit this verse's grammar/context, and preserve negation,
pronoun person/case and verb person/tense exactly):
{glossary_hints or "none"}

Rules:
- Every numbered token must appear at least once, in increasing token
  order. Do not skip, invent or reorder tokens.
- Split sandhi where needed: use several entries with the same token
  number for the split parts of that token.
- Each entry is [token_number, word in Telugu lipi, meaning in Telugu].
- Give a clear meaning, usually 1-10 Telugu words; include a short
  identification in parentheses when a name or technical term needs it.
- Never repeat the word itself as its meaning, and never give grammar
  labels such as "karmadharaya", "verb", "pronoun", "కృత్ ప్రత్యయం" or
  "క్రియారూపం" instead of meaning. For example, नाम must mean "పేరు",
  not "నామం"; a dative word's meaning must show "కి/కొరకు", not merely
  repeat the stem in Telugu lipi.
- Preserve case relations in the meaning where Telugu needs them
  (for example instrumental "చేత/తో", dative "కొరకు/కి", vocative address).
- If a printed word is doubtful, keep it and mark the meaning with
  [ముద్రిత పాఠం సందేహాస్పదం — చూడండి గమనిక].
- Output ONLY valid JSON in exactly this shape:
{{"w": [[1, "...", "..."], [2, "...", "..."]]}}
{retry_feedback}"""


def single_verse(verse_devanagari: str, context: str = "",
                 summary_min_words: int | None = None,
                 retry_feedback: str = "", parser_hints: str = "",
                 glossary_hints: str = "",
                 source_language: str = "sanskrit") -> tuple[str, str]:
    """All verse fields in one call (prompt version 17 speed path).

    The verse, same-book context and grounding hints are sent once;
    the older path repeated them in pratipadartha, tatparyam,
    vivaranam, bhavam and review calls. Every field keeps the same
    rules and is validated with the same gates before acceptance.
    """
    tokens = source_tokens(verse_devanagari)
    numbered = " ".join(
        f"{index}:{token}" for index, token in enumerate(tokens, 1))
    hints = ""
    if parser_hints:
        hints += f"\nParser split hints (advisory): {parser_hints}"
    if glossary_hints:
        hints += ("\nGlossary hints (advisory; preserve negation, pronoun "
                  f"person/case, verb person/tense): {glossary_hints}")
    min_words = f" and at least {summary_min_words} words" if summary_min_words else ""
    script_note = (" The verse is Sanskrit written in Telugu script; "
                   "give pratipadartha words in Telugu lipi as printed."
                   if source_language == "telugu" else "")
    return _system_for(source_language), f"""Give all fields for this verse in Telugu, in one JSON reply.{script_note}

Verse: {verse_devanagari}
Numbered tokens: {numbered}
Context (this book only, for speaker/syntax): {context or "none"}{hints}

Rules:
- "w": pratipadartha entries [token_number, word in Telugu lipi, meaning
  in Telugu]. Every numbered token at least once, in order; split sandhi
  and long compounds into several entries with the same token number.
  Clear meaning 1-10 words, identification in parentheses if needed,
  case relations shown (చేత/తో, కొరకు/కి, vocative). Never repeat the
  word as its meaning; never grammar labels. Doubtful printed word:
  mark meaning [ముద్రిత పాఠం సందేహాస్పదం — చూడండి గమనిక].
- "tatparyam": full meaning, connected Telugu prose, one short
  paragraph. Silently identify speaker, subject, verb, object,
  vocative, negation, question; preserve person/number/tense/case.
  Never a word-by-word list ("X అంటే Y"), never add names/events not
  in the verse; context resolves who speaks, adds no new event.
- "vivaranam": simple expanded explanation for a common reader, fresh
  wording (not a copy of tatparyam), at least 1.6x the tatparyam word
  count{min_words}. Only this verse + supplied context; never invent
  speaker, event, motive or outcome.
- "bhavam": {BHAVAM_RULES}
- "note": "" unless a printed reading is doubtful/damaged/impossible;
  then state it is kept exactly as printed, not silently emended.
- Output ONLY valid JSON:
{{"w": [[1, "...", "..."]], "tatparyam": "...", "vivaranam": "...",
  "bhavam": "...", "note": ""}}
{retry_feedback}"""


def tatparyam(
    verse_devanagari: str,
    verse_telugu: str = "",
    pratipadartha_text: str = "",
    context: str = "",
    retry_feedback: str = "",
    parser_hints: str = "",
    glossary_hints: str = "",
    source_language: str = "sanskrit",
) -> tuple[str, str]:
    # Compatibility: older callers passed (devanagari, telugu, meanings).
    # Only Devanagari + meanings + same-book context are sent to the model.
    script = "Telugu script" if source_language == "telugu" else "Devanagari"
    return _system_for(source_language), f"""Give the tatparyam (full meaning) of this verse in Telugu prose.

Verse ({script}): {verse_devanagari}
Word meanings: {pratipadartha_text}
Local Sanskrit parser split hints (advisory; reject a wrong split):
{parser_hints or "none"}
Bundled glossary hints for common words (advisory; reject a gloss that
does not fit this verse's grammar/context, and preserve negation,
pronoun person/case and verb person/tense exactly):
{glossary_hints or "none"}
Same-book context (speaker/chapter/neighbours, for syntax only):
{context or "No neighbouring context available."}

Rules:
- Before writing, silently identify the speaker, subject, verb, object,
  vocative address, negation and question form. Preserve person, number,
  tense/mood and case relations; a vocative is the person addressed, not
  the subject, and an instrumental is "by/with", not a new subject.
- Faithful to the verse; natural, clear Telugu sentences; one short paragraph.
- Write connected prose only. Never repeat the word-by-word list, and
  never write patterns such as "X అంటే Y, Z అంటే W".
- Do not add commentary, stories, names or information not in the verse.
  Context may resolve who speaks, never add a new event.
- Output only the Telugu tatparyam, no heading.
{retry_feedback}"""


def summary(
    verse_telugu: str,
    tatparyam_text: str,
    min_words: int,
    previous_attempt: str = "",
    context: str = "",
    retry_feedback: str = "",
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
Story context from this book only:
{context or "No neighbouring context available."}
{retry_note}
Rules:
- Very simple Telugu, as if explaining to a neighbour.
- MUST be longer than the tatparyam: write at least {min_words} words.
  Aim for about {aim_low}-{aim_high} words, a few sentences more than
  the tatparyam. Do not write fewer than {min_words} words.
- Explain the situation and what the verse teaches. Mention the speaker
  or previous/next connection only when the supplied context states it;
  never invent a speaker, event, motive or outcome.
- Do not merely copy or rephrase the tatparyam sentence by sentence:
  explain the words, relationship and point in fresh simple Telugu.
- Use only this verse and the supplied story context from the same book;
  do not import material from outside books.
- Stay faithful; do not contradict the tatparyam.
- Output only the Telugu explanation, no heading.
{retry_feedback}"""


def _image_tradition_rules(source_language: str,
                           source_type: str = "") -> str:
    if source_type == "youtube" or source_language in {"hindi", "english"}:
        return """- Preserve the source's own tradition, period, culture and setting
  exactly as the text states them. Do not force Hindu elements onto a
  scene that is not Hindu, and do not add another religion's
  architecture, clothing, symbols or figures unless the source scene
  itself explicitly requires them. If the source scene is explicitly
  Hindu, describe it as an ancient Hindu/Indian setting with correct
  named deity/character appearance, clothing, architecture and ritual
  objects, without inventing deity attributes."""
    return """- State explicitly that this is an ancient Hindu/Indian sacred
  setting. Name the deity or character exactly as in the text and give
  their correct appearance, attributes, vahana, weapons and clothing
  only when the text or well-established iconography for that named
  deity requires them; do not invent deity attributes.
- Describe Hindu clothing and setting accurately where appropriate:
  dhoti, angavastram or saree, tilak, sacred thread and rudraksha for
  rishis/devotees; Hindu temple shikhara or gopuram, diya, lotus,
  conch and kamandalu only when scene-appropriate.
- Include no other-religion architecture, clothing, symbols or figures
  (for example mosque, minaret, church, cathedral, cross, crescent,
  stained glass, hijab/burqa, priest robe or angel wings, or
  Buddhist/Jain monk robes/statues) unless the source scene itself
  explicitly requires them."""


def image_prompt(tatparyam_text: str, summary_text: str,
                 source_language: str = "sanskrit",
                 source_type: str = "") -> tuple[str, str]:
    return _system_for(source_language), f"""Describe one visual scene from this verse/paragraph for an image generator.

Meaning: {tatparyam_text}
Explanation: {summary_text}

Output ONLY 2-3 detailed English sentences naming who is present, where
they are, what physical action is happening, their clothing/objects,
and the period setting. Prefer one clear focal subject or a small
group, faces visible, hands natural, and period-accurate
clothing/objects. Avoid abstract concepts, glowing effects, crowds,
modern objects, and impossible anatomy. No style words, no text or
letters in the scene.
{_image_tradition_rules(source_language, source_type)}"""


def image_caption(summary_text: str) -> tuple[str, str]:
    return SYSTEM, f"""Write a one-line Telugu caption for an illustration of this scene.

Explanation: {summary_text}

Output only the Telugu caption, at most 15 words."""


def bhavam_and_note(verse_devanagari: str, tatparyam_text: str,
                    summary_text: str,
                    retry_feedback: str = "",
                    source_language: str = "sanskrit",
                    context: str = "") -> tuple[str, str]:
    script = "Telugu script" if source_language == "telugu" else "Devanagari"
    return _system_for(source_language), f"""Write the bhavam (detailed description) of this verse in Telugu,
and an honesty note only if the printed reading is doubtful.

Verse ({script}): {verse_devanagari}
Context (this book only): {context or "none"}
Tatparyam: {tatparyam_text}
Vivaranam: {summary_text}

Rules:
- Bhavam: {BHAVAM_RULES}
- Note: empty string unless a word/reading in the source is doubtful,
  damaged or grammatically impossible. Then state the printed reading,
  that it is kept exactly as printed, and do not silently emend it.
- Output ONLY valid JSON: {{"bhavam": "...", "note": "..."}}
{retry_feedback}"""


def review_fields(verse_devanagari: str, pratipadartha_text: str,
                  tatparyam_text: str, vivaranam_text: str,
                  bhavam_text: str, context: str = "", parser_hints: str = "",
                  glossary_hints: str = "",
                  source_language: str = "sanskrit") -> tuple[str, str]:
    script = "Telugu script" if source_language == "telugu" else "Devanagari"
    return _system_for(source_language), f"""You are a strict Sanskrit-to-Telugu editor. Review
the draft fields against the source verse and return corrected fields.

Source verse ({script}): {verse_devanagari}
Context from this book only:
{context or "No neighbouring context available."}
Local Sanskrit parser split hints (advisory; reject a wrong split):
{parser_hints or "none"}
Bundled glossary hints for common words (advisory; reject a gloss that
does not fit this verse's grammar/context, and preserve negation,
pronoun person/case and verb person/tense exactly):
{glossary_hints or "none"}

Draft pratipadartha: {pratipadartha_text}
Draft tatparyam: {tatparyam_text}
Draft vivaranam: {vivaranam_text}
Draft bhavam: {bhavam_text}

Check and fix, for any book:
- wrong word meanings, missed sandhi splits, tautologies, grammar labels;
- subject/object/vocative/instrumental/negation/question errors;
- invented speakers, events, names or outcomes not in the verse/context;
- unnatural or incorrect Telugu, copied word lists, repetition.
Keep correct parts. Tatparyam must be connected prose. Vivaranam must be
longer than tatparyam and explain in fresh simple Telugu. Bhavam must be
the detailed description: {BHAVAM_RULES}
Do not shrink bhavam below that detailed length. Do not add
outside-book material.

Output ONLY valid JSON:
{{"pratipadartha": "word = meaning; word = meaning",
  "tatparyam": "...", "vivaranam": "...", "bhavam": "..."}}"""


def book_introduction(title: str, chapter_summary: str,
                      opening: str, closing: str,
                      source_note: str = "",
                      scope: str = "full book",
                      source_language: str = "sanskrit",
                      prose: bool | None = None,
                      source_type: str = "") -> tuple[str, str]:
    if prose is None:
        prose = source_language in {"hindi", "english"}
    if prose:
        language = ("Sanskrit" if source_language == "sanskrit" else
                    "Telugu" if source_language == "telugu" else
                    language_name(source_language))
        youtube_note = (
            "This book was made locally from the audio of the YouTube "
            "source in the source note: audio was transcribed on this "
            "computer, then translated/cleaned paragraph by paragraph. "
            "Transcription and translation are drafts and may contain "
            "hearing errors. "
            if source_type == "youtube" else "")
        return _system_for(source_language), f"""Write a book introduction (పుస్తక పరిచయం) in clear Telugu.

Book title: {title}
Source language: {language}
Processed scope: {scope}
Chapters and paragraph counts in the processed scope:
{chapter_summary}
Opening Telugu translation: {opening}
Closing Telugu translation: {closing}
Source note supplied by user: {source_note or "not supplied"}

Rules:
- Three or four short paragraphs.
- Explain the subject/story frame from the supplied opening/closing only,
  and say plainly that this is a paragraph-by-paragraph Telugu translation
  of the {language} source, prepared locally as a draft. {youtube_note}
- State chapter/paragraph totals only for the processed scope above. If
  the scope is a selected portion/sample, say so plainly and never present
  its counts as the whole book's totals.
- Say unreadable source passages are marked in place, never filled in
  from another edition or by guesswork.
- Do not invent author/source facts beyond the supplied source note.
- Output only Telugu introduction paragraphs, no heading."""
    presentation = (
        "the original Telugu-script verse, pratipadartha, tatparyam, "
        "vivaranam, bhavam, and pictures at suitable places"
        if source_language == "telugu" else
        "Devanagari, Telugu lipi, pratipadartha, tatparyam, vivaranam, "
        "bhavam, and pictures at suitable places")
    return _system_for(source_language), f"""Write a book introduction (పుస్తక పరిచయం) in clear Telugu.

Book title: {title}
Processed scope: {scope}
Chapters and verse counts in the processed scope:
{chapter_summary}
Opening meaning: {opening}
Closing meaning: {closing}
Source note supplied by user: {source_note or "not supplied"}

Rules:
- Four or five short paragraphs.
- Explain the story frame, main subject, and how each verse is presented:
  {presentation}.
- State chapter/verse totals only for the processed scope above. If the
  scope is a selected portion/sample, say so plainly and never present
  its counts as the whole book's totals.
- Say doubtful printed readings are kept exactly and noted, never
  silently corrected by guesswork.
- Do not invent source/manuscript facts beyond the supplied source note.
- Output only Telugu introduction paragraphs, no heading."""


def cover_prompt(title: str, introduction: str,
                 source_language: str = "sanskrit",
                 source_type: str = "") -> tuple[str, str]:
    subject = ("central figure or subject" if source_type == "youtube"
               or source_language in {"hindi", "english"}
               else "central sacred figure or subject")
    return _system_for(source_language), f"""Describe one vertical book-cover scene for this book.

Title: {title}
Introduction: {introduction[:1200]}

Output ONLY 2-3 detailed English sentences naming the {subject},
setting, action, clothing/objects and mood. No text or letters in the
scene.
{_image_tradition_rules(source_language, source_type)}"""


def translate_paragraph(source_text: str, source_language: str,
                        context: str = "",
                        retry_feedback: str = "",
                        cleanup_transcript: bool = False) -> tuple[str, str]:
    """Faithful prose translation/cleanup into Telugu.

    Hindi/English/Sanskrit/other spoken languages are translated.
    Telugu prose (a Telugu YouTube transcript) stays Telugu and is only
    cleaned for punctuation/readability; it is not verse mode.
    """
    language = language_name(source_language)
    cleanup_rule = (
        "- The source may be a speech transcript: repair punctuation, "
        "sentence breaks and obvious hearing/spelling errors only where "
        "the intended words are clear from context; remove filler and "
        "exact repetitions, but never invent or omit content.\n"
        if cleanup_transcript else "")
    if source_language == "telugu":
        return _system_for(source_language), f"""Clean this Telugu transcript paragraph into clear written Telugu.

Same-book context (neighbouring paragraphs, for names/pronouns only;
do not copy the context):
{context or "No neighbouring context available."}

Paragraph to clean:
{source_text}

Rules:
- Keep it Telugu and preserve the complete meaning, person, tense,
  negation, questions, dialogue, names, numbers and emphasis.
- Repair punctuation, sentence breaks and obvious transcript spelling
  errors only where the intended words are clear. Remove filler words
  and exact repetitions. Do not summarise, shorten, explain, add
  commentary or omit sentences.
{cleanup_rule}- Output ONLY the cleaned Telugu paragraph, with no heading, label or
  quotes around the whole paragraph.
{retry_feedback}"""
    if source_language == "sanskrit":
        language = "Sanskrit (Devanagari or romanised transcript)"
    return _system_for(source_language), f"""Translate this {language} paragraph into Telugu.

Same-book context (neighbouring paragraphs, for pronouns/names only;
do not translate the context):
{context or "No neighbouring context available."}

Paragraph to translate:
{source_text}

Rules:
- Faithful, complete translation: preserve meaning, person, tense,
  negation, questions, dialogue, names, numbers and emphasis. Do not
  summarise, shorten, explain, add commentary or omit sentences.
- Hindi instructions with Sanskrit mantras: translate the Hindi
  instruction into Telugu, but preserve each mantra/viniyoga as a
  mantra in Telugu lipi (transliterate every readable mantra word
  exactly, do not paraphrase it away, do not invent missing mantra
  words, and never leave Devanagari in the output). A readable
  mantra/viniyoga is NOT unclear: do not put "[అస్పష్టంగా ఉంది]"
  before, inside or after it. Use that marker at most once in the
  whole paragraph, only for a truly unreadable OCR-garbage span,
  instead of inventing a story, name or event.
- Natural, clear Telugu prose in the same paragraph shape and similar
  length (word count) to the source. Never repeat a sentence, phrase
  or syllable in a loop. Keep proper names recognisable in Telugu
  lipi; keep numbers/dates accurate.
{cleanup_rule}- Output ONLY the Telugu translation, with no heading, label, quotes
  around the whole paragraph, or original-language text.
{retry_feedback}"""


def cleanup_telugu_transcript(source_text: str, context: str = "",
                              retry_feedback: str = "") -> tuple[str, str]:
    """Constrained Telugu transcript cleanup: spelling/punctuation only.

    The reply must stay the same text at the same length -- this is
    proofreading a Whisper transcript, not rewriting or translating.
    """
    return _system_for("telugu"), f"""Proofread this Telugu speech-transcript text. Fix ONLY spelling, word-joining/splitting and punctuation errors that are clear from context (obvious Whisper mis-hearings of common Telugu words).

Same-book context (neighbouring paragraphs, for names only; do not copy it):
{context or "No neighbouring context available."}

Transcript text to proofread:
{source_text}

Rules:
- Output the SAME text, corrected: same sentences, same meaning, same person/tense/negation/questions/names/numbers, and almost the same number of words (within about 15%).
- Do NOT summarise, shorten, expand, explain, translate, add commentary, invent words, or replace clear words with synonyms.
- Remove replacement characters and foreign-script gibberish tokens. Keep genuine English names/terms as they are.
- If a word is unclear, keep it as-is rather than guessing a different meaning.
- Output ONLY the corrected Telugu text, with no heading, label or quotes.
{retry_feedback}"""


def review_translation(source_text: str, draft: str, source_language: str,
                       context: str = "",
                       cleanup_transcript: bool = False) -> tuple[str, str]:
    language = language_name(source_language)
    task = ("cleaned Telugu transcript" if source_language == "telugu"
            else "corrected complete Telugu translation")
    return _system_for(source_language), f"""You are a strict {language}-to-Telugu editor.
Compare the draft Telugu text with the source paragraph and return a
{task}.

Same-book context (for pronouns/names only):
{context or "No neighbouring context available."}

Source paragraph:
{source_text}

Draft Telugu text:
{draft}

Fix mistranslations, omissions, additions, wrong names/numbers, negation
or question errors, punctuation and unnatural Telugu. Keep correct parts.
Do not summarise or add commentary. Output ONLY the corrected Telugu text."""


def translate_heading(heading: str, source_language: str) -> tuple[str, str]:
    language = language_name(source_language)
    return _system_for(source_language), f"""Translate this {language} chapter heading into Telugu.

Heading: {heading}

Output ONLY the short Telugu heading, with no label or explanation.
Keep any chapter number, name and timestamp accurate."""
