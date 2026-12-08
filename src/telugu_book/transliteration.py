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


# Reverse map, used only internally (glossary/parser hints for a
# Telugu-script source) -- the book itself always keeps the original
# Telugu verse exactly as printed, never a Devanagari conversion.
_REVERSE_TABLE = {ord(b): a for a, b in _PAIRS}
_REVERSE_TABLE[ord("\u0c3c")] = "\u093c"  # Telugu nukta -> Devanagari nukta
# Vedic accent marks used on Telugu-script Veda pages (svarita/anudatta
# and related signs) have no plain Devanagari book equivalent here; drop
# them for hint lookup so the underlying word can still match.
for _cp in (0x0c3d, 0x0c3e, 0x0c3f, 0x0c40, 0x0c41, 0x0c42, 0x0c43,
            0x0c44, 0x0c45, 0x0c46, 0x0c47, 0x0c48, 0x0c49, 0x0c4a,
            0x0c4b, 0x0c4c, 0x0c4d, 0x0c4e, 0x0c4f, 0x0c55, 0x0c56,
            0x0c62, 0x0c63):
    # Only the accent-like marks below are dropped; vowel signs/virama
    # in this range are already in _REVERSE_TABLE and must be kept.
    if _cp in (0x0c55, 0x0c56):
        _REVERSE_TABLE.setdefault(_cp, "")
for _mark in ("\u0951", "\u0952", "\u1cd0", "\u1cd1", "\u1cd2", "\u1cd3",
              "\u1cd4", "\u1cd5", "\u1cd6", "\u1cd7", "\u1cd8", "\u1cd9",
              "\u1cda", "\u1cdb", "\u1cdc", "\u1cdd", "\u1cde", "\u1cdf",
              "\u1ce0", "\u1ce1", "\u1ce2", "\u1ce3", "\u1ce4", "\u1ce5",
              "\u1ce6", "\u1ce7", "\u1ce8", "\u1ce9", "\u1cea", "\u1ceb",
              "\u1cec", "\u1ced", "\u1cee", "\u1cef", "\u1cf0", "\u1cf1",
              "\u1cf2", "\u1cf3", "\u1cf4", "\u1cf5", "\u1cf6", "\u1cf7",
              "\u1cf8", "\u1cf9", "\u1cfa", "\u1cfb", "\u1cfc", "\u1cfd",
              "\u1cfe", "\u1cff", "\ua8e0", "\ua8e1", "\ua8e2", "\ua8e3",
              "\ua8e4", "\ua8e5", "\ua8e6", "\ua8e7", "\ua8e8", "\ua8e9",
              "\ua8ea", "\ua8eb", "\ua8ec", "\ua8ed", "\ua8ee", "\ua8ef",
              "\ua8f0", "\ua8f1"):
    _REVERSE_TABLE[ord(_mark)] = ""


def telugu_to_devanagari(text: str) -> str:
    return (text or "").translate(_REVERSE_TABLE)


def contains_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def contains_telugu(text: str) -> bool:
    return any("\u0c00" <= ch <= "\u0c7f" for ch in text)


def word_count(text: str) -> int:
    return len([w for w in re.split(r"\s+", text.strip()) if w])
