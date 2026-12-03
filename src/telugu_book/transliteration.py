"""Deterministic Devanagari -> Telugu lipi transliteration.

Devanagari and Telugu Unicode blocks are laid out in parallel, so most
characters map by a fixed offset; exceptions are listed explicitly. This is
a script conversion only -- it never translates or 'improves' the verse.
"""
from __future__ import annotations

import re

_PAIRS = [
    # signs / independent vowels
    ("ँ", "ఁ"), ("ं", "ం"), ("ः", "ః"),
    ("अ", "అ"), ("आ", "ఆ"), ("इ", "ఇ"), ("ई", "ఈ"), ("उ", "ఉ"), ("ऊ", "ఊ"),
    ("ऋ", "ఋ"), ("ॠ", "ౠ"), ("ऌ", "ఌ"), ("ॡ", "ౡ"),
    ("ए", "ఏ"), ("ऐ", "ఐ"), ("ओ", "ఓ"), ("औ", "ఔ"),
    # consonants
    ("क", "క"), ("ख", "ఖ"), ("ग", "గ"), ("घ", "ఘ"), ("ङ", "ఙ"),
    ("च", "చ"), ("छ", "ఛ"), ("ज", "జ"), ("झ", "ఝ"), ("ञ", "ఞ"),
    ("ट", "ట"), ("ठ", "ఠ"), ("ड", "డ"), ("ढ", "ఢ"), ("ण", "ణ"),
    ("त", "త"), ("थ", "థ"), ("द", "ద"), ("ध", "ధ"), ("न", "న"),
    ("प", "ప"), ("फ", "ఫ"), ("ब", "బ"), ("भ", "భ"), ("म", "మ"),
    ("य", "య"), ("र", "ర"), ("ल", "ల"), ("व", "వ"),
    ("श", "శ"), ("ष", "ష"), ("स", "స"), ("ह", "హ"), ("ळ", "ళ"),
    # dependent vowel signs (matras), virama, avagraha
    ("ा", "ా"), ("ि", "ి"), ("ी", "ీ"), ("ु", "ు"), ("ू", "ూ"),
    ("ृ", "ృ"), ("ॄ", "ౄ"), ("ॢ", "ౢ"), ("ॣ", "ౣ"),
    ("े", "ే"), ("ै", "ై"), ("ो", "ో"), ("ौ", "ౌ"),
    ("्", "్"), ("ऽ", "ఽ"),
    # digits
    ("०", "౦"), ("१", "౧"), ("२", "౨"), ("३", "౩"), ("४", "౪"),
    ("५", "౫"), ("६", "౬"), ("७", "౭"), ("८", "౮"), ("९", "౯"),
    # om
    ("ॐ", "౐"),
]
_TABLE = {ord(a): b for a, b in _PAIRS}

# Precomposed nukta letters (Hindi/Urdu sounds): keep base + Telugu nukta so
# the distinction is preserved deterministically.
_NUKTA = {
    "\u0958": "క\u0c3c",  # क़
    "\u0959": "ఖ\u0c3c",  # ख़
    "\u095a": "గ\u0c3c",  # ग़
    "\u095b": "జ\u0c3c",  # ज़
    "\u095c": "డ\u0c3c",  # ड़
    "\u095d": "ఢ\u0c3c",  # ढ़
    "\u095e": "ఫ\u0c3c",  # फ़
    "\u095f": "య\u0c3c",  # य़
    "\u093c": "\u0c3c",   # combining nukta
}
for _k, _v in _NUKTA.items():
    _TABLE[ord(_k)] = _v

# Vedic accent marks have no Telugu equivalent in ordinary book fonts; drop
# them rather than emitting tofu. Danda । ॥, ZWJ/ZWNJ and punctuation pass
# through unchanged, preserving verse line structure.
for _cp in range(0x0951, 0x0958):
    _TABLE[_cp] = ""


def devanagari_to_telugu(text: str) -> str:
    return text.translate(_TABLE)


def contains_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def contains_telugu(text: str) -> bool:
    return any("\u0c00" <= ch <= "\u0c7f" for ch in text)


def word_count(text: str) -> int:
    return len([w for w in re.split(r"\s+", text.strip()) if w])
